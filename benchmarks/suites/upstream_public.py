"""Verified upstream public & zero-Docker local-sandbox benchmarks.

Includes: MATH-500, Global-MMLU-Lite, AA-LCR v1.1 (with AA-LCR_extracted-text.zip),
HLE-Diamond (HF_TOKEN gated), MMMU-Pro (both parquet shards + all images),
VIALS-AA (multi-image structs + metadata bounds), and LiveCodeBench (local sandbox).
"""
from __future__ import annotations

import ast
import base64
import csv
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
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
    extract_json_block,
    extract_mcq,
    judge_answer,
    math_answers_match,
    run_isolated_python,
    run_parallel,
    summarize_rows,
)

_BENCH_DIR = Path(__file__).resolve().parent.parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
GLOBAL_MMLU_BASE = "https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite/resolve/main"
GLOBAL_MMLU_LANGS = ("en", "es", "fr", "de", "zh", "ja", "pt", "ar", "hi", "ko", "it", "id", "bn", "cs", "sw")
AA_LCR_URL = "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/AA-LCR_Dataset.csv"
AA_LCR_ZIP_URL = "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/extracted_text/AA-LCR_extracted-text.zip"
HLE_DIAMOND_PARQUET = "https://huggingface.co/datasets/cais/hle-diamond/resolve/main/data/test-00000-of-00001.parquet"
MMMU_PRO_SHARDS = (
    "https://huggingface.co/datasets/MMMU/MMMU_Pro/resolve/main/standard%20(10%20options)/test-00000-of-00002.parquet",
    "https://huggingface.co/datasets/MMMU/MMMU_Pro/resolve/main/standard%20(10%20options)/test-00001-of-00002.parquet",
)
VIALS_PARQUET = "https://huggingface.co/datasets/Handshake-AI-Research/VIALS/resolve/main/data/tasks/test-00000-of-00001.parquet"

_AA_LCR_JUDGE_SYSTEM = (
    "You are a strict grading assistant for AA-LCR v1.1. Accept equivalent notation, units, "
    "rounding within 0.5%, or reordered multi-item lists when all values match the reference answer. "
    "Reject guesses, wrong numbers, or missing required items."
)


def _emit(cb: Callable[[dict[str, Any]], None] | None, stage: str, done: int, total: int, passed: int, errors: int, leaks: int) -> None:
    if cb is None:
        return
    cb({
        "stage": stage, "status": "running", "pillar": stage,
        "completed": done, "total": total,
        "score_pct": round(100.0 * passed / done, 2) if done else None,
        "errors": errors, "leaks": leaks,
    })


def sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF8"):
        return "image/gif"
    return "image/png"


def _extract_image_bytes(val: Any) -> bytes | None:
    if isinstance(val, bytes):
        return val
    if isinstance(val, dict) and isinstance(val.get("bytes"), bytes):
        return val["bytes"]
    return None


def _build_vision_messages(prompt_text: str, images: list[bytes]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for img in images:
        mime = sniff_image_mime(img)
        b64 = base64.b64encode(img).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return [{"role": "user", "content": content}]


def parse_mmmu_options(opts: Any) -> list[str]:
    if isinstance(opts, list):
        return [str(x) for x in opts]
    if isinstance(opts, str):
        raw = opts.strip()
        if not raw:
            return []
        for parser in (ast.literal_eval, json.loads):
            try:
                val = parser(raw)
                if isinstance(val, list):
                    return [str(x) for x in val]
            except (ValueError, SyntaxError):
                continue
    return []


def _norm_exact_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip()).casefold().rstrip(".")


def _strict_answer_match(pred: str, target: str) -> bool:
    if not pred or not target:
        return False
    if _norm_exact_text(pred) == _norm_exact_text(target):
        return True
    return math_answers_match(pred, target)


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
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(1024))
            ok = _eval_math_500_row(it, rep["content"])
            return {
                "id": str(it.get("unique_id") or idx),
                "status": "pass" if ok else "wrong",
                "completion_tokens": rep["completion_tokens"],
                "leaks": rep["leaks"],
                "pred": extract_boxed(rep["content"])[:80],
                "target": str(it["answer"])[:80],
            }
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
        p = download_cached(url, cache_dir / "gambit" / "global_mmlu", filename=f"{lang}.parquet")
        tbl = pq.read_table(p).to_pylist()[:per_lang]
        if not tbl:
            raise RuntimeError(f"Global-MMLU-Lite parquet empty for language {lang!r}")
        for r in tbl:
            r["_lang"] = lang
            items.append(r)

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
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(512))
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


def _norm_lcr_key(s: str) -> str:
    return unicodedata.normalize("NFC", str(s or "")).strip().casefold()


def _load_aa_lcr_doc_index(zip_path: Path) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    by_set_name: dict[tuple[str, str], str] = {}
    by_name: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            candidates = [info.filename]
            if not (info.flag_bits & 0x800):
                try:
                    candidates.append(info.filename.encode("cp437").decode("utf-8"))
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
            raw_txt = zf.read(info).decode("utf-8", errors="replace")
            for cand in candidates:
                parts = cand.replace("\\", "/").split("/")
                base = _norm_lcr_key(parts[-1])
                if not base:
                    continue
                if len(parts) >= 2:
                    doc_set = _norm_lcr_key(parts[-2])
                    by_set_name[(doc_set, base)] = raw_txt
                by_name.setdefault(base, raw_txt)
    return by_set_name, by_name


def _assemble_aa_lcr_docs(
    row: dict[str, Any],
    by_set_name: dict[tuple[str, str], str],
    by_name: dict[str, str],
) -> str:
    doc_set = _norm_lcr_key(row.get("document_set_id") or "")
    raw_names = str(row.get("data_source_filenames") or "")
    names = [n.strip() for n in raw_names.split(";") if n.strip()]
    chunks: list[str] = []
    for name in names:
        key = _norm_lcr_key(name)
        txt = by_set_name.get((doc_set, key))
        if txt is None:
            txt = by_name.get(key)
        if txt is None:
            raise RuntimeError(f"AA-LCR document missing from zip: set={doc_set!r} file={name!r}")
        chunks.append(f"--- FILE: {name} ---\n{txt}")
    docs = "\n\n".join(chunks).strip()
    if not docs:
        raise RuntimeError(f"AA-LCR row {row.get('question_id')!r} resolved zero documents")
    return docs


def run_aa_lcr(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["aa_lcr"]
    csv_path = download_cached(AA_LCR_URL, cache_dir / "gambit", filename="AA-LCR_Dataset.csv")
    zip_path = download_cached(AA_LCR_ZIP_URL, cache_dir / "gambit", filename="AA-LCR_extracted-text.zip")
    by_set_name, by_name = _load_aa_lcr_doc_index(zip_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        items = list(csv.DictReader(fh))[: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        qid = str(it.get("question_id") or idx)
        try:
            docs = _assemble_aa_lcr_docs(it, by_set_name, by_name)
            q = str(it.get("question") or "")
            target = str(it.get("answer") or "")
            prompt = f"{docs}\n\nQuestion: {q}\nGive only the concise exact final answer."
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(1024), timeout_s=300.0)
            pred = rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client, system_prompt=_AA_LCR_JUDGE_SYSTEM)
            else:
                ok = _strict_answer_match(pred, target)
            return {"id": qid, "status": "pass" if ok else "wrong", "doc_chars": len(docs), "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": qid, "status": "error", "error": str(exc)[:200]}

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
            rep = client.chat([{"role": "user", "content": q + "\n\nGive your concise final answer."}], max_tokens=client.effective_max_tokens(1024))
            pred = extract_boxed(rep["content"]) if "\\boxed" in rep["content"] else rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client)
            else:
                ok = _strict_answer_match(pred, target)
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


def run_mmmu_pro(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["mmmu_pro"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    items: list[dict[str, Any]] = []
    for s_idx, url in enumerate(MMMU_PRO_SHARDS):
        path = download_cached(url, cache_dir / "gambit", filename=f"mmmu_pro_10opt_shard{s_idx}.parquet")
        items.extend(pq.read_table(path).to_pylist())
        if len(items) >= cap:
            break
    items = items[:cap]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        rid = str(it.get("id") or idx)
        try:
            images: list[bytes] = []
            for k in range(1, 8):
                b = _extract_image_bytes(it.get(f"image_{k}"))
                if b:
                    images.append(b)
            if not images:
                raise RuntimeError(f"MMMU-Pro row {rid} contained zero images")
            opts = parse_mmmu_options(it.get("options"))
            if not opts:
                raise RuntimeError(f"MMMU-Pro row {rid} options failed to parse")
            letters = "ABCDEFGHIJ"
            opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts) if i < len(letters))
            prompt = f"{it.get('question', '')}\n{opt_lines}\nRespond with a single letter A-J."
            msgs = _build_vision_messages(prompt, images)
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(512))
            pick = extract_mcq(rep["content"], "ABCDEFGHIJ")
            ok = pick == str(it.get("answer") or "").strip().upper()
            return {"id": rid, "images": len(images), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": rid, "status": "error", "error": str(exc)[:200]}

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


def _vials_answer_matches(pred: str, target: str, metadata: Any) -> bool:
    if isinstance(metadata, dict):
        lo = metadata.get("answer_lower_bound")
        hi = metadata.get("answer_upper_bound")
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and math.isfinite(lo) and math.isfinite(hi):
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", pred.replace(",", ""))
            if nums:
                try:
                    val = float(nums[-1])
                    if lo <= val <= hi:
                        return True
                except ValueError:
                    pass
    return _strict_answer_match(pred, target)


def run_vials_vision(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["vials_vision"]
    path = download_cached(VIALS_PARQUET, cache_dir / "gambit", filename="vials_tasks.parquet")
    items = pq.read_table(path).to_pylist()[: (meta["fast_n"] if fast else meta["default_n"])]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        rid = str(it.get("id") or idx)
        try:
            images: list[bytes] = []
            raw_imgs = it.get("images")
            if isinstance(raw_imgs, list):
                for entry in raw_imgs:
                    b = _extract_image_bytes(entry)
                    if b:
                        images.append(b)
            if not images:
                b_single = _extract_image_bytes(it.get("image") or it.get("image_1"))
                if b_single:
                    images.append(b_single)
            if not images:
                raise RuntimeError(f"VIALS row {rid} contained zero images")
            q = str(it.get("question") or "")
            target = str(it.get("answer") or "")
            msgs = _build_vision_messages(q + "\nGive only the concise final answer.", images)
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(512))
            pred = rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client)
            else:
                ok = _vials_answer_matches(pred, target, it.get("metadata"))
            return {"id": rid, "images": len(images), "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": rid, "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "vials_vision", done, total, passed, errors, leaks)

    eff_c = 1 if client.provider in ("local", "openai-compat") else min(max(1, concurrency), 4)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    return summarize_rows("vials_vision", rows, time.perf_counter() - t0, meta=meta, extra={"used_judge": judge_client is not None})


def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in str(s or "").strip().splitlines()).casefold()


def grade_livecode_local(code: str, cases: list[dict[str, str]], *, timeout_s: float = 4.0, total_timeout_s: float = 30.0) -> dict[str, Any]:
    """Grade stdin/stdout LiveCodeBench cases via isolated local Python subprocess (zero Docker)."""
    program = extract_code_block(code, "python")
    try:
        compile(program, "<submission>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return {"status": "compile_error", "cases_passed": 0, "cases_total": len(cases)}
    deadline = time.monotonic() + total_timeout_s
    with tempfile.TemporaryDirectory(prefix="openllms-lcb-") as td:
        wd = Path(td)
        for i, case in enumerate(cases):
            rem = deadline - time.monotonic()
            if rem <= 0:
                return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
            res = run_isolated_python(program, stdin=case["input"], cwd=wd, timeout_s=min(timeout_s, rem))
            if res["status"] == "timeout":
                return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
            if not res["ok"]:
                return {"status": "runtime_error", "cases_passed": i, "cases_total": len(cases)}
            if _norm_stdout(res["stdout"]) != _norm_stdout(case["output"]):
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

    def _work(_idx: int, it: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat([{"role": "user", "content": it["prompt"]}], max_tokens=client.effective_max_tokens(2048))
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


def _sc_math_grader() -> tuple[bool, bool]:
    pos = (
        math_answers_match("-1/2", "-\\frac{1}{2}")
        and math_answers_match("\\frac{-1}{2}", "-\\frac{1}{2}")
        and math_answers_match("-0.5", "-\\frac{1}{2}")
        and math_answers_match("90", "90^\\circ")
        and math_answers_match("3\\sqrt{13}", "\\sqrt{117}")
        and math_answers_match("(3, \\pi/2)", "\\left( 3, \\frac{\\pi}{2} \\right)")
        and math_answers_match("1,000", "1000")
    )
    neg = (
        (not math_answers_match("12", "(1, 2)"))
        and (not math_answers_match("357", "3, 5, 7"))
        and (not math_answers_match("(1, 23)", "(12, 3)"))
        and (not _strict_answer_match("Step 1: ... Final answer: 8", "1"))
    )
    return pos, neg


def _sc_mcq_and_json() -> tuple[bool, bool]:
    pos = (
        extract_mcq("The answer is B") == "B"
        and extract_mcq("The answer is (C).") == "C"
        and extract_mcq("The correct option is **D.**") == "D"
        and extract_mcq("Respuesta: C") == "C"
        and extract_mcq("答案：A") == "A"
        and extract_json_block('First {"a": 1} then {"a": 2}') == {"a": 2}
        and extract_json_block('Note {see above}: {"x": 1}') == {"x": 1}
        and parse_mmmu_options("['alpha', 'beta']") == ["alpha", "beta"]
        and sniff_image_mime(b"\xff\xd8\xff\xe0") == "image/jpeg"
        and sniff_image_mime(b"\x89PNG\r\n\x1a\n") == "image/png"
    )
    neg = (extract_mcq("I am not sure what to pick here.") is None) and (extract_json_block("not json") is None)
    return pos, neg


def _sc_livecode() -> tuple[bool, bool]:
    cases = [{"input": "2 3\n", "output": "5\n"}]
    ok = grade_livecode_local("```python\na,b=map(int,input().split())\nprint(f'{a+b}   ')\n```", cases)["status"] == "pass"
    bad = grade_livecode_local("print(0)", cases)["status"] != "pass"
    return ok, bad


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "math_500": run_math_500,
    "global_mmlu_lite": run_global_mmlu_lite,
    "aa_lcr": run_aa_lcr,
    "hle_diamond": run_hle_diamond,
    "mmmu_pro": run_mmmu_pro,
    "vials_vision": run_vials_vision,
    "livecode_local": run_livecode_local,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "math_grader": _sc_math_grader,
    "mcq_json_vision_parsers": _sc_mcq_and_json,
    "livecode_local": _sc_livecode,
}
