"""Upstream public & zero-Docker local-sandbox benchmarks (MATH-500, Global-MMLU-Lite, AA-LCR, HLE-D, MMMU-Pro, VIALS, LiveCodeBench, SciCode, EnterpriseOps-Gym)."""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import (
    OpenAICompatClient,
    download_cached,
    extract_boxed,
    extract_code_block,
    extract_mcq,
    judge_answer,
    math_answers_match,
    numbers_match,
    run_isolated_python,
    run_parallel,
    summarize_rows,
)

_BENCH_DIR = Path(__file__).resolve().parent.parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
GLOBAL_MMLU_BASE = "https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite/resolve/main/data"
GLOBAL_MMLU_LANGS = ("en", "es", "fr", "de", "zh", "ja", "pt", "ru", "ar", "hi", "ko", "it", "tr", "vi", "id")
AA_LCR_URL = "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/AA-LCR_dataset.csv"
HLE_DIAMOND_PARQUET = "https://huggingface.co/datasets/cais/hle-diamond/resolve/main/data/test-00000-of-00001.parquet"
MMMU_PRO_PARQUET = "https://huggingface.co/datasets/MMMU/MMMU_Pro/resolve/main/standard%20(10%20options)/test-00000-of-00001.parquet"
VIALS_PARQUET = "https://huggingface.co/datasets/Handshake-AI-Research/VIALS/resolve/main/data/test-00000-of-00001.parquet"
SCICODE_URL = "https://raw.githubusercontent.com/scicode-bench/SciCode/main/eval/data/problems_all.jsonl"


def _emit(cb: Callable[[dict[str, Any]], None] | None, stage: str, done: int, total: int, passed: int, errors: int, leaks: int) -> None:
    if cb is None:
        return
    cb({
        "stage": stage, "status": "running", "pillar": stage,
        "completed": done, "total": total,
        "score_pct": round(100.0 * passed / done, 2) if done else None,
        "errors": errors, "leaks": leaks,
    })


def _eval_math_500_row(item: dict[str, Any], pred_text: str) -> bool:
    ans = extract_boxed(pred_text)
    return math_answers_match(ans, str(item["answer"]))


def run_math_500(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["math_500"]
    path = download_cached(MATH500_URL, cache_dir / "gambit", filename="math_500_test.jsonl")
    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cap = meta["fast_n"] if fast else meta["default_n"]
    items = items[:cap]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        prompt = f"Solve the following math problem. Put your final answer inside \\boxed{{...}}.\n\n{it['problem']}"
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=max(client.max_tokens, 1024))
            ok = _eval_math_500_row(it, rep["content"])
            status = "pass" if ok else "wrong"
            return {"id": str(it.get("unique_id") or idx), "status": status, "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"], "pred": extract_boxed(rep["content"])[:80], "target": str(it["answer"])[:80]}
        except Exception as exc:
            return {"id": str(it.get("unique_id") or idx), "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "math_500", done, total, passed, errors, leaks)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("math_500", rows, time.perf_counter() - t0, meta=meta)


def run_global_mmlu_lite(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["global_mmlu_lite"]
    per_lang = 5 if fast else 20
    items: list[dict[str, Any]] = []
    for lang in GLOBAL_MMLU_LANGS:
        url = f"{GLOBAL_MMLU_BASE}/{lang}/test-00000-of-00001.parquet"
        try:
            p = download_cached(url, cache_dir / "gambit" / "global_mmlu", filename=f"{lang}.parquet")
            tbl = pq.read_table(p).to_pylist()[:per_lang]
            for r in tbl:
                r["_lang"] = lang
                items.append(r)
        except Exception:
            continue
    if not items:
        raise RuntimeError("Could not download any Global-MMLU-Lite language parquet files.")
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"{it['question']}\n"
            f"A. {it['option_a']}\nB. {it['option_b']}\nC. {it['option_c']}\nD. {it['option_d']}\n"
            "Answer with a single letter A, B, C, or D."
        )
        lang = it["_lang"]
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=256)
            pick = extract_mcq(rep["content"], "ABCD")
            ok = pick == str(it["answer"]).strip().upper()
            return {"id": f"{lang}/{it.get('sample_id', idx)}", "lang": lang, "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": f"{lang}/{idx}", "lang": lang, "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "global_mmlu_lite", done, total, passed, errors, leaks)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    lang_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        lg = str(row.get("lang") or "")
        if lg:
            lang_stats[lg][0] += 1
            lang_stats[lg][1] += int(row.get("status") == "pass")
    by_lang = {k: round(100.0 * v[1] / v[0], 2) for k, v in sorted(lang_stats.items()) if v[0] > 0}
    macro = round(sum(by_lang.values()) / len(by_lang), 2) if by_lang else None
    return summarize_rows("global_mmlu_lite", rows, time.perf_counter() - t0, meta=meta, extra={"by_language": by_lang, "macro_pct": macro})


def run_aa_lcr(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import csv

    meta = GAMBIT_CATALOG["aa_lcr"]
    path = download_cached(AA_LCR_URL, cache_dir / "gambit", filename="aa_lcr.csv")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        items = list(csv.DictReader(fh))[: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        docs = it.get("document") or it.get("documents") or it.get("context") or ""
        q = it.get("question") or ""
        target = str(it.get("answer") or "")
        prompt = f"{docs}\n\nQuestion: {q}\nGive a concise exact final answer."
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=512, timeout_s=300.0)
            pred = rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client)
            else:
                ok = math_answers_match(pred, target) or (target.casefold() in pred.casefold() if target else False)
            return {"id": str(it.get("question_id") or idx), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": str(it.get("question_id") or idx), "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "aa_lcr", done, total, passed, errors, leaks)

    # Keep 100K long-context requests serialized so single >64K big slots are never contended.
    rows = run_parallel(items, _work, concurrency=1, on_item_done=_done)
    return summarize_rows("aa_lcr", rows, time.perf_counter() - t0, meta=meta, extra={"used_judge": judge_client is not None})


def run_hle_diamond(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not token:
        raise RuntimeError(
            "HLE-Diamond is gated on Hugging Face (cais/hle-diamond). "
            "Accept dataset terms on HF and set HF_TOKEN in dashboard/.env or your environment."
        )
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["hle_diamond"]
    path = download_cached(HLE_DIAMOND_PARQUET, cache_dir / "gambit", filename="hle_diamond.parquet", bearer_token=token)
    raw = pq.read_table(path).to_pylist()
    items = [r for r in raw if not r.get("image")][: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        q = str(it.get("question") or "")
        target = str(it.get("answer") or "")
        try:
            rep = client.chat([{"role": "user", "content": q + "\n\nGive your concise final answer."}], max_tokens=max(client.max_tokens, 1024))
            pred = extract_boxed(rep["content"]) if "\\boxed" in rep["content"] else rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client)
            else:
                ok = math_answers_match(pred, target)
            return {"id": str(it.get("id") or idx), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": str(it.get("id") or idx), "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "hle_diamond", done, total, passed, errors, leaks)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("hle_diamond", rows, time.perf_counter() - t0, meta=meta, extra={"used_judge": judge_client is not None})


def _extract_image_bytes(val: Any) -> bytes | None:
    if isinstance(val, bytes):
        return val
    if isinstance(val, dict) and isinstance(val.get("bytes"), bytes):
        return val["bytes"]
    return None


def _build_vision_message(prompt_text: str, img_bytes: bytes, mime: str = "image/png") -> list[dict[str, Any]]:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }
    ]


def run_mmmu_pro(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["mmmu_pro"]
    path = download_cached(MMMU_PRO_PARQUET, cache_dir / "gambit", filename="mmmu_pro_10opt.parquet")
    items = pq.read_table(path).to_pylist()[: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        img = _extract_image_bytes(it.get("image_1") or it.get("image"))
        opts = it.get("options")
        if isinstance(opts, str):
            try:
                opts = json.loads(opts)
            except ValueError:
                opts = []
        letters = "ABCDEFGHIJ"
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts or []) if i < len(letters))
        prompt = f"{it.get('question', '')}\n{opt_lines}\nRespond with a single letter A-J."
        msgs = _build_vision_message(prompt, img) if img else [{"role": "user", "content": prompt}]
        try:
            rep = client.chat(msgs, max_tokens=512)
            pick = extract_mcq(rep["content"], "ABCDEFGHIJ")
            ok = pick == str(it.get("answer") or "").strip().upper()
            return {"id": str(it.get("id") or idx), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": str(it.get("id") or idx), "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "mmmu_pro", done, total, passed, errors, leaks)

    # Local vision servers typically admit one full-size image request at a time.
    eff_c = 1 if client.provider in ("local", "openai-compat") else min(max(1, concurrency), 4)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    return summarize_rows("mmmu_pro", rows, time.perf_counter() - t0, meta=meta)


def run_vials_vision(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["vials_vision"]
    path = download_cached(VIALS_PARQUET, cache_dir / "gambit", filename="vials.parquet")
    items = pq.read_table(path).to_pylist()[: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        img = _extract_image_bytes(it.get("image") or it.get("image_1"))
        q = str(it.get("question") or "")
        target = str(it.get("answer") or "")
        msgs = _build_vision_message(q + "\nGive your concise final answer.", img) if img else [{"role": "user", "content": q}]
        try:
            rep = client.chat(msgs, max_tokens=512)
            pred = rep["content"].strip()
            ok = judge_answer(q, target, pred, judge_client) if judge_client else (math_answers_match(pred, target) or (target.casefold() in pred.casefold() if target else False))
            return {"id": str(it.get("id") or idx), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": str(it.get("id") or idx), "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "vials_vision", done, total, passed, errors, leaks)

    eff_c = 1 if client.provider in ("local", "openai-compat") else min(max(1, concurrency), 4)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    return summarize_rows("vials_vision", rows, time.perf_counter() - t0, meta=meta)


def grade_livecode_local(code: str, cases: list[dict[str, str]], *, timeout_s: float = 4.0) -> dict[str, Any]:
    """Grade stdin/stdout LiveCodeBench cases via isolated local Python subprocess (zero Docker)."""
    program = extract_code_block(code, "python")
    try:
        compile(program, "<submission>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return {"status": "compile_error", "cases_passed": 0, "cases_total": len(cases)}
    with tempfile.TemporaryDirectory(prefix="openllms-lcb-") as td:
        wd = Path(td)
        for i, case in enumerate(cases):
            res = run_isolated_python(program, stdin=case["input"], cwd=wd, timeout_s=timeout_s)
            if res["status"] == "timeout":
                return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
            if not res["ok"]:
                return {"status": "runtime_error", "cases_passed": i, "cases_total": len(cases)}
            if res["stdout"].strip().casefold() != case["output"].strip().casefold():
                return {"status": "wrong", "cases_passed": i, "cases_total": len(cases)}
    return {"status": "pass", "cases_passed": len(cases), "cases_total": len(cases)}


def run_livecode_local(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import mac_panels

    meta = GAMBIT_CATALOG["livecode_local"]
    items = list(mac_panels.livecode(cache_dir))
    if fast:
        items = items[: meta["fast_n"]]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat([{"role": "user", "content": it["prompt"]}], max_tokens=max(client.max_tokens, 2048))
            g = grade_livecode_local(rep["content"], it["target"])
            return {"id": it["id"], "status": g["status"], "cases_passed": g["cases_passed"], "cases_total": g["cases_total"], "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": it["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "livecode_local", done, total, passed, errors, leaks)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("livecode_local", rows, time.perf_counter() - t0, meta=meta)


def run_scicode(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["scicode"]
    if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("scipy") is None:
        raise RuntimeError(
            "SciCode tests require numpy and scipy in the active Python environment. "
            "Install them (pip install numpy scipy) or run Terminal-Science RE (pure stdlib zero-dep)."
        )
    path = download_cached(SCICODE_URL, cache_dir / "gambit", filename="scicode_problems.jsonl")
    problems = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cap = meta["fast_n"] if fast else meta["default_n"]
    sub_tasks: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for prob in problems:
        for step in prob.get("sub_steps") or []:
            sub_tasks.append((f"{prob.get('problem_id')}/{step.get('step_number')}", prob, step))
            if len(sub_tasks) >= cap:
                break
        if len(sub_tasks) >= cap:
            break
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, item: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        tid, prob, step = item
        prompt = (
            f"Background:\n{step.get('step_background') or prob.get('problem_background_main', '')}\n\n"
            f"Step:\n{step.get('step_description_prompt', '')}\n\n"
            f"Function header:\n{step.get('function_header', '')}\n\n"
            "Return only complete Python code."
        )
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=max(client.max_tokens, 2048))
            code = extract_code_block(rep["content"], "python")
            tests = "\n".join(str(t) for t in (step.get("test_cases") or []))
            res = run_isolated_python(code + "\n\n" + tests, timeout_s=15.0)
            ok = bool(res["ok"])
            return {"id": tid, "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": tid, "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "scicode", done, total, passed, errors, leaks)

    rows = run_parallel(sub_tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("scicode", rows, time.perf_counter() - t0, meta=meta)


def evaluate_sql_verifiers(db_paths: dict[str, Path], verifiers: list[dict[str, Any]]) -> list[bool]:
    """Execute pinned EnterpriseOps-Gym database_state SQL verifiers directly via stdlib sqlite3."""
    results: list[bool] = []
    for rule in verifiers:
        vc = rule.get("validation_config") or {}
        gym = str(rule.get("gym_name") or "")
        db_path = db_paths.get(gym)
        if db_path is None or not db_path.is_file():
            results.append(False)
            continue
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(str(vc["query"])).fetchone()
            actual = row[0] if row else 0
            expected = vc["expected_value"]
            cmp_type = vc["comparison_type"]
            if cmp_type == "equals":
                results.append(str(actual) == str(expected) or (numbers_match(actual, expected, rel_tol=1e-6, abs_tol=1e-6)))
            elif cmp_type == "greater_than":
                results.append(float(actual or 0) > float(expected))
            else:
                results.append(False)
        except Exception:
            results.append(False)
        finally:
            conn.close()
    return results


def _make_sqlite_gym_tools(servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = [str(s["mcp_server_name"]) for s in servers]
    return [
        {
            "type": "function",
            "function": {
                "name": "list_tables",
                "description": f"List SQLite tables for one of the gym databases: {names}",
                "parameters": {"type": "object", "properties": {"gym_name": {"type": "string", "enum": names}}, "required": ["gym_name"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_sql",
                "description": "Execute a SELECT query on a gym SQLite database and return JSON rows.",
                "parameters": {"type": "object", "properties": {"gym_name": {"type": "string", "enum": names}, "sql": {"type": "string"}}, "required": ["gym_name", "sql"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "exec_sql",
                "description": "Execute an INSERT/UPDATE/DELETE statement on a gym SQLite database and commit.",
                "parameters": {"type": "object", "properties": {"gym_name": {"type": "string", "enum": names}, "sql": {"type": "string"}}, "required": ["gym_name", "sql"]},
            },
        },
    ]


def run_enterprise_ops_local(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    """Run pinned ServiceNow EnterpriseOps-Gym tasks via in-process SQLite tool runner (zero Docker)."""
    import mac_panels

    meta = GAMBIT_CATALOG["enterprise_ops_local"]
    items = list(mac_panels.enterprise(cache_dir))
    if fast:
        items = items[: meta["fast_n"]]
    zip_path = mac_panels.asset("seeds", cache_dir)
    # Pre-read unique seed DB bytes on the main thread so worker threads never share a ZipFile handle.
    seed_bytes: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for it in items:
            for srv in it["servers"]:
                sf = srv["seed_database_file"]
                if sf not in seed_bytes:
                    seed_bytes[sf] = zf.read(sf)

    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="openllms-ops-") as td:
            wd = Path(td)
            db_paths: dict[str, Path] = {}
            for srv in it["servers"]:
                gname = str(srv["mcp_server_name"])
                dest = wd / f"{gname}.db"
                dest.write_bytes(seed_bytes[srv["seed_database_file"]])
                db_paths[gname] = dest

            def _dispatch(tool_name: str, args: dict[str, Any], _dbs=db_paths) -> str:
                g = str(args.get("gym_name") or "")
                if g not in _dbs:
                    return json.dumps({"error": f"Unknown gym_name {g!r}"})
                conn = sqlite3.connect(str(_dbs[g]))
                try:
                    if tool_name == "list_tables":
                        cur = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall()
                        return json.dumps([{"name": r[0], "schema": r[1]} for r in cur])
                    if tool_name == "query_sql":
                        cur = conn.execute(str(args.get("sql") or ""))
                        cols = [d[0] for d in (cur.description or [])]
                        return json.dumps([dict(zip(cols, r)) for r in cur.fetchmany(50)])
                    if tool_name == "exec_sql":
                        conn.execute(str(args.get("sql") or ""))
                        conn.commit()
                        return json.dumps({"ok": True, "changes": conn.total_changes})
                    return json.dumps({"error": f"Unknown tool {tool_name}"})
                except Exception as exc:
                    return json.dumps({"error": str(exc)})
                finally:
                    conn.close()

            try:
                sys_prompt = (it.get("system") or "") + "\nUse list_tables, query_sql, and exec_sql to inspect and update the database state."
                res = client.run_tool_loop(sys_prompt, it["prompt"], _make_sqlite_gym_tools(it["servers"]), _dispatch, max_turns=16)
                checks = evaluate_sql_verifiers(db_paths, it["target"])
                ok = bool(checks) and all(checks)
                return {"id": it["id"], "area": it["area"], "status": "pass" if ok else "wrong", "checks": checks, "turns": res["turns"], "completion_tokens": res["completion_tokens"], "leaks": res["leaks"]}
            except Exception as exc:
                return {"id": it["id"], "area": it["area"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "enterprise_ops_local", done, total, passed, errors, leaks)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("enterprise_ops_local", rows, time.perf_counter() - t0, meta=meta)


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "math_500": run_math_500,
    "global_mmlu_lite": run_global_mmlu_lite,
    "aa_lcr": run_aa_lcr,
    "hle_diamond": run_hle_diamond,
    "mmmu_pro": run_mmmu_pro,
    "vials_vision": run_vials_vision,
    "livecode_local": run_livecode_local,
    "scicode": run_scicode,
    "enterprise_ops_local": run_enterprise_ops_local,
}
