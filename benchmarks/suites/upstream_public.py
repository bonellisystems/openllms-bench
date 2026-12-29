"""Verified upstream public & zero-Docker local-sandbox benchmarks.

Includes: MATH-500, Global-MMLU-Lite, AA-LCR v1.1 (with AA-LCR_extracted-text.zip),
HLE-Diamond (HF_TOKEN gated), MMMU-Pro (both parquet shards + all images),
VIALS-AA (multi-image structs + metadata bounds), and LiveCodeBench (local sandbox).
"""
from __future__ import annotations

import ast
import base64
import csv
import hashlib
import json
import math
import os
import random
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
    judge_rubric_criteria,
    math_answers_match,
    row_telemetry,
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
HEALTHBENCH_HARD_URL = "https://huggingface.co/datasets/openai/healthbench/resolve/main/hard_2025-05-08-21-00-10.jsonl"
MLCR_QUESTIONS_URL = "https://huggingface.co/datasets/Wisedocs/mlcr-dataset/resolve/main/data/questions/train-00000-of-00001.parquet"
MLCR_SUMMARIES_URL = "https://huggingface.co/datasets/Wisedocs/mlcr-dataset/resolve/main/data/cases_summaries/train-00000-of-00001.parquet"

_AA_LCR_JUDGE_SYSTEM = (
    "You are a strict grading assistant for AA-LCR v1.1. Accept equivalent notation, units, "
    "rounding within 0.5%, or reordered multi-item lists when all values match the reference answer. "
    "Reject guesses, wrong numbers, or missing required items."
)
_MLCR_JUDGE_SYSTEM = (
    "You are a strict medical long-context grading assistant for MLCR-AA. Decide whether `candidate` "
    "captures all key clinical facts, dates, values, and conclusions in `reference` without introducing "
    "any claim contradicting the reference medical record. Accept concise clinical wording and equivalent "
    "date/unit formatting; reject missing required items or fabricated/contradictory clinical details."
)
_HLE_JUDGE_SYSTEM = (
    "You are a strict grading assistant for HLE-Diamond. Extract the final answer stated by `candidate` "
    "(ignoring intermediate derivation steps) and decide whether it is mathematically or factually equivalent "
    "to `reference` for `question`. Allow equivalent notation, units, and trivial rounding (<1%) when numerical; "
    "reject wrong values, missing answers, or hedged contradictions."
)
_HLE_PARQUET_API = "https://huggingface.co/api/datasets/cais/hle-diamond/parquet/default/test"
_MAX_VISION_B64_BYTES = 4_800_000


def _fit_vision_image(data: bytes, mime: str, max_b64_bytes: int = _MAX_VISION_B64_BYTES) -> tuple[bytes, str]:
    """Downscale oversized images (>~4.8 MB base64) to JPEG so cloud gateways never return HTTP 400/413."""
    if len(base64.b64encode(data)) <= max_b64_bytes:
        return data, mime
    try:
        from PIL import Image
        import io
    except ImportError:
        return data, mime
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            for max_side in (2048, 1600, 1280, 1024):
                scale = min(1.0, max_side / max(w, h, 1))
                resized = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS) if scale < 1.0 else rgb
                for q in (88, 76, 64, 50):
                    buf = io.BytesIO()
                    resized.save(buf, format="JPEG", quality=q, optimize=True)
                    raw_out = buf.getvalue()
                    if len(base64.b64encode(raw_out)) <= max_b64_bytes:
                        return raw_out, "image/jpeg"
    except Exception:
        return data, mime
    return data, mime


def _row_has_image(row: dict[str, Any]) -> bool:
    for k in ("image", "image_preview", "images"):
        val = row.get(k)
        if val is None:
            continue
        if isinstance(val, str):
            if val.strip():
                return True
        elif isinstance(val, bytes):
            if val:
                return True
        elif isinstance(val, dict):
            b = val.get("bytes")
            p = val.get("path")
            if (isinstance(b, bytes) and len(b) > 0) or (isinstance(p, str) and p.strip()):
                return True
        elif isinstance(val, list):
            if any(_row_has_image({"image": item}) for item in val):
                return True
    return False


def _natural_sort_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.casefold() for tok in re.split(r"(\d+)", str(text or ""))]


def _emit(
    cb: Callable[[dict[str, Any]], None] | None,
    stage: str,
    done: int,
    total: int,
    passed: int,
    errors: int,
    leaks: int,
    *,
    wall_s: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> None:
    if cb is None:
        return
    ev: dict[str, Any] = {
        "stage": stage, "status": "running", "pillar": stage,
        "completed": done, "total": total,
        "score_pct": round(100.0 * passed / done, 2) if done else None,
        "errors": errors, "leaks": leaks,
        "wall_s": round(max(0.0, wall_s), 2),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "reasoning_tokens": int(reasoning_tokens),
    }
    if wall_s > 0 and completion_tokens > 0:
        ev["tps"] = round(completion_tokens / wall_s, 1)
    cb(ev)


def sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF8"):
        return "image/gif"
    raise ValueError("Unsupported or corrupt image payload (expected PNG, JPEG, WebP, or GIF)")


def _extract_image_bytes(val: Any) -> bytes | None:
    if isinstance(val, bytes) and val:
        return val
    if isinstance(val, dict) and isinstance(val.get("bytes"), bytes) and val["bytes"]:
        return val["bytes"]
    return None


def _build_vision_messages(prompt_text: str, images: list[bytes]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for img in images:
        mime = sniff_image_mime(img)
        fit_bytes, fit_mime = _fit_vision_image(img, mime)
        b64 = base64.b64encode(fit_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{fit_mime};base64,{b64}"}})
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
    cleaned = re.sub(r"\s+", " ", str(s or "").strip())
    if cleaned.endswith(".") and not cleaned.endswith(".."):
        cleaned = cleaned[:-1]
    return cleaned


def _strict_answer_match(pred: str, target: str) -> bool:
    p_clean = _norm_exact_text(pred)
    t_clean = _norm_exact_text(target)
    if not p_clean or not t_clean:
        return False
    # Preserve case for units/symbols (5 mW != 5 MW, Co != CO, M != m).
    if p_clean == t_clean:
        return True
    is_short_symbol = (len(p_clean) <= 2 and p_clean.isalpha()) or (len(t_clean) <= 2 and t_clean.isalpha())
    if (
        not is_short_symbol
        and p_clean.casefold() == t_clean.casefold()
        and not re.search(r"\d\s*[A-Za-z]+|\b(?:[A-Z][a-z]|[a-z][A-Z])\b", p_clean + " " + t_clean)
    ):
        return True
    return math_answers_match(pred, target)


def _row_err_msg(exc: Exception) -> str:
    from .runtime import redact_secrets
    return redact_secrets(str(exc))[:200]


def _check_reply_status(rep: dict[str, Any]) -> tuple[str, str] | None:
    fin = rep.get("finish_reason")
    if fin == "content_filter":
        return ("refused", "content_filter")
    raw_c = rep.get("content")
    text = raw_c if isinstance(raw_c, str) else ""
    if fin in ("length", "max_tokens"):
        return ("cut", "truncated_empty" if not text.strip() else "truncated_length")
    if not text.strip():
        return ("wrong", "empty_response")
    return None


def _eval_math_500_row(item: dict[str, Any], pred_text: str) -> bool:
    ans = extract_boxed(pred_text)
    raw_tgt = item.get("answer")
    return math_answers_match(ans, "" if raw_tgt is None else str(raw_tgt))


def _local_peak_slo_c(client: Any, stage: str, concurrency: int, default_local_cap: int) -> int | None:
    try:
        from ..provider_router import is_local_endpoint, lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency
    except ImportError:
        from provider_router import is_local_endpoint, lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency  # type: ignore
    c_prov = getattr(client, "provider", "")
    c_url = getattr(client, "base_url", "")
    if not is_local_endpoint(c_prov, c_url):
        return None
    slo = lookup_local_rig_peak_slo(c_url)
    if slo:
        return resolve_local_peak_slo_concurrency(c_prov, c_url, stage, concurrency, peak_slo=slo)
    return min(max(1, concurrency), default_local_cap)


def run_math_500(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["math_500"]
    path = download_cached(MATH500_URL, cache_dir / "gambit", filename="math_500_test.jsonl")
    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cap = meta["fast_n"] if fast else meta["default_n"]
    items = items[:cap]
    for idx_v, it in enumerate(items):
        if not isinstance(it, dict) or not str(it.get("problem") or "").strip() or it.get("answer") is None or str(it.get("answer")).strip() == "":
            raise RuntimeError(f"MATH-500 row {it.get('unique_id', idx_v) if isinstance(it, dict) else idx_v} missing problem/answer")
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            prompt = f"Solve the following math problem. Put your final answer inside \\boxed{{...}}.\n\n{it['problem']}"
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(1024, local_cap=15360))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": str(it.get("unique_id") or idx), "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            ok = _eval_math_500_row(it, rep["content"])
            raw_tgt = it.get("answer")
            return {
                "id": str(it.get("unique_id") or idx),
                "status": "pass" if ok else "wrong",
                "finish_reason": rep.get("finish_reason"),
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                "pred": extract_boxed(rep["content"])[:80],
                "target": ("" if raw_tgt is None else str(raw_tgt))[:80],
            }
        except Exception as exc:
            return {"id": str(it.get("unique_id") or idx), "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "math_500", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("math_500", rows, time.perf_counter() - t0, meta=meta, expected_n=cap)


def run_global_mmlu_lite(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["global_mmlu_lite"]
    per_lang = 10 if fast else 20
    items: list[dict[str, Any]] = []
    for lang in GLOBAL_MMLU_LANGS:
        url = f"{GLOBAL_MMLU_BASE}/{lang}/test-00000-of-00001.parquet"
        p = download_cached(url, cache_dir / "gambit" / "global_mmlu", filename=f"{lang}.parquet")
        all_rows = pq.read_table(p).to_pylist()
        if not all_rows:
            raise RuntimeError(f"Global-MMLU-Lite parquet empty for language {lang!r}")
        # Seeded subject-stratified sampling across varied IDs per language.
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all_rows:
            subj = str(r.get("subject") or r.get("category") or "unknown")
            groups[subj].append(r)
        rng = random.Random(int(hashlib.sha256(f"global_mmlu_lite:{lang}".encode()).hexdigest()[:8], 16))
        keys = sorted(groups.keys())
        rng.shuffle(keys)
        for k in keys:
            groups[k].sort(key=lambda x: str(x.get("sample_id", "")))
            rng.shuffle(groups[k])
        picked: list[dict[str, Any]] = []
        pos_map = {k: 0 for k in keys}
        while len(picked) < per_lang:
            progressed = False
            for k in keys:
                if len(picked) >= per_lang:
                    break
                if pos_map[k] < len(groups[k]):
                    picked.append(groups[k][pos_map[k]])
                    pos_map[k] += 1
                    progressed = True
            if not progressed:
                break
        if len(picked) < per_lang:
            raise RuntimeError(f"Global-MMLU-Lite insufficient rows for language {lang!r}: {len(picked)}/{per_lang}")
        for r in picked:
            for req_k in ("question", "option_a", "option_b", "option_c", "option_d", "answer"):
                if r.get(req_k) is None or not str(r.get(req_k)).strip():
                    raise RuntimeError(f"Global-MMLU-Lite row missing {req_k!r} for language {lang!r}")
            if str(r["answer"]).strip().upper() not in ("A", "B", "C", "D"):
                raise RuntimeError(f"Global-MMLU-Lite invalid answer {r['answer']!r} for language {lang!r}")
            r["_lang"] = lang
            items.append(r)

    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        lang = it["_lang"]
        rid = f"{lang}/{it.get('sample_id', idx)}"
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            prompt = (
                f"{it['question']}\n"
                f"A. {it['option_a']}\nB. {it['option_b']}\nC. {it['option_c']}\nD. {it['option_d']}\n"
                "Answer with a single letter A, B, C, or D."
            )
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(512, local_cap=15360))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": rid, "lang": lang, "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            pick = extract_mcq(rep["content"], "ABCD")
            raw_ans = it.get("answer")
            ok = pick == ("" if raw_ans is None else str(raw_ans)).strip().upper()
            return {"id": rid, "lang": lang, "status": "pass" if ok else "wrong", "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
        except Exception as exc:
            return {"id": rid, "lang": lang, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "global_mmlu_lite", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    expected_n = per_lang * len(GLOBAL_MMLU_LANGS)
    rows = run_parallel(items, _work, concurrency=concurrency, on_item_done=_done)
    lang_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        lg = str(row.get("lang") or "")
        if lg:
            lang_stats[lg][0] += 1
            lang_stats[lg][1] += int(row.get("status") == "pass")
            lang_stats[lg][2] += int(row.get("status") == "error")
    any_lang_err = any(v[2] > 0 or v[0] < per_lang for v in lang_stats.values())
    by_lang = {
        k: (round(100.0 * v[1] / v[0], 2) if (v[2] == 0 and v[0] == per_lang) else None)
        for k, v in sorted(lang_stats.items())
        if v[0] > 0
    }
    valid_langs = [v for v in by_lang.values() if isinstance(v, (int, float))]
    macro = (
        round(sum(valid_langs) / len(valid_langs), 2)
        if (len(by_lang) == len(GLOBAL_MMLU_LANGS) and not any_lang_err and len(valid_langs) == len(GLOBAL_MMLU_LANGS))
        else None
    )
    return summarize_rows(
        "global_mmlu_lite", rows, time.perf_counter() - t0, meta=meta,
        expected_n=expected_n, extra={"by_language": by_lang, "macro_pct": macro},
    )


def _norm_lcr_key(s: str) -> str:
    return unicodedata.normalize("NFC", str(s or "")).strip().casefold()


def _load_aa_lcr_doc_index(zip_path: Path) -> tuple[dict[tuple[str, str], str], dict[str, str | None]]:
    by_set_name: dict[tuple[str, str], str] = {}
    by_name: dict[str, str | None] = {}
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
            raw_txt = zf.read(info).decode("utf-8", errors="strict")
            for cand in candidates:
                parts = cand.replace("\\", "/").split("/")
                base = _norm_lcr_key(parts[-1])
                if not base:
                    continue
                if len(parts) >= 2:
                    doc_set = _norm_lcr_key(parts[-2])
                    sk = (doc_set, base)
                    if sk in by_set_name and by_set_name[sk] != raw_txt:
                        raise RuntimeError(f"AA-LCR conflicting duplicate document in zip: set={doc_set!r} file={base!r}")
                    by_set_name[sk] = raw_txt
                if base in by_name and by_name[base] != raw_txt:
                    by_name[base] = None  # Mark ambiguous basename across distinct files
                elif base not in by_name:
                    by_name[base] = raw_txt
    return by_set_name, by_name


def _assemble_aa_lcr_docs(
    row: dict[str, Any],
    by_set_name: dict[tuple[str, str], str],
    by_name: dict[str, str | None],
) -> str:
    doc_set = _norm_lcr_key(row.get("document_set_id") or "")
    raw_names = str(row.get("data_source_filenames") or "")
    names = [n.strip() for n in raw_names.split(";") if n.strip()]
    chunks: list[str] = []
    for name in names:
        key = _norm_lcr_key(name)
        if doc_set:
            txt = by_set_name.get((doc_set, key))
        else:
            if key in by_name and by_name[key] is None:
                raise RuntimeError(f"AA-LCR ambiguous basename without document_set_id: file={name!r}")
            txt = by_name.get(key)
        if txt is None or not txt.strip():
            raise RuntimeError(f"AA-LCR document missing or empty in zip: set={doc_set!r} file={name!r}")
        chunks.append(f"--- FILE: {name} ---\n{txt}")
    docs = "\n\n".join(chunks).strip()
    if not docs:
        raise RuntimeError(f"AA-LCR row {row.get('question_id')!r} resolved zero documents")
    return docs


def run_aa_lcr(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["aa_lcr"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    csv_path = download_cached(AA_LCR_URL, cache_dir / "gambit", filename="AA-LCR_Dataset.csv")
    zip_path = download_cached(AA_LCR_ZIP_URL, cache_dir / "gambit", filename="AA-LCR_extracted-text.zip")
    by_set_name, by_name = _load_aa_lcr_doc_index(zip_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        items = list(csv.DictReader(fh))[:cap]
    for idx_v, it in enumerate(items):
        if not str(it.get("question") or "").strip() or it.get("answer") is None or not str(it.get("answer")).strip():
            raise RuntimeError(f"AA-LCR row {it.get('question_id', idx_v)} missing question/answer")
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        qid = str(it.get("question_id") or idx)
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            docs = _assemble_aa_lcr_docs(it, by_set_name, by_name)
            q = "" if it.get("question") is None else str(it.get("question"))
            target = "" if it.get("answer") is None else str(it.get("answer"))
            prompt = f"{docs}\n\nQuestion: {q}\nGive only the concise exact final answer."
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(1024), timeout_s=max(300.0, client.timeout_s))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": qid, "status": trunc_err[0], "reason": trunc_err[1], "doc_chars": len(docs), "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            pred = rep["content"].strip()
            if judge_client is not None:
                ok = judge_answer(q, target, pred, judge_client, system_prompt=_AA_LCR_JUDGE_SYSTEM)
            else:
                ok = _strict_answer_match(pred, target)
            return {"id": qid, "status": "pass" if ok else "wrong", "doc_chars": len(docs), "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
        except Exception as exc:
            return {"id": qid, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "aa_lcr", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    # Keep 100K long-context requests serialized unless local rig configures Peak SLO concurrency.
    eff_lcr = _local_peak_slo_c(client, "aa_lcr", concurrency, 1)
    rows = run_parallel(items, _work, concurrency=eff_lcr if eff_lcr is not None else 1, on_item_done=_done)
    return summarize_rows(
        "aa_lcr", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap,
        grading_mode="llm_judge" if judge_client is not None else "deterministic",
        judge_model=judge_client.model if judge_client is not None else "",
        extra={"used_judge": judge_client is not None},
    )


def _extract_hle_final_answer(text: str, answer_type: str = "") -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    m_ea = list(re.finditer(r"(?:Exact\s+Answer|Final\s+Answer)\s*:\s*(.+)", raw, re.IGNORECASE))
    if m_ea:
        tail = m_ea[-1].group(1).strip().splitlines()[0].strip()
        return extract_boxed(tail) if "\\boxed" in tail else tail
    if "\\boxed" in raw:
        return extract_boxed(raw)
    if answer_type.lower() == "multiplechoice":
        pick = extract_mcq(raw, "ABCDEFGHIJ")
        if pick:
            return pick
    return raw


def run_hle_diamond(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    token = (os.environ.get("HF_TOKEN") or "").strip() or (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "HLE-Diamond is gated on Hugging Face (cais/hle-diamond). "
            "Accept dataset terms on HF and set HF_TOKEN in dashboard/.env or your environment."
        )
    import pyarrow.parquet as pq
    import urllib.request

    meta = GAMBIT_CATALOG["hle_diamond"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    # Resolve shard URLs dynamically via HF parquet API, falling back to pinned single-shard URL.
    shard_urls: list[str] = [HLE_DIAMOND_PARQUET]
    try:
        req = urllib.request.Request(_HLE_PARQUET_API, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            discovered = json.loads(resp.read().decode("utf-8"))
        if isinstance(discovered, list) and discovered and all(isinstance(u, str) and u.startswith("https://huggingface.co/") for u in discovered):
            shard_urls = discovered
    except Exception:
        pass
    raw: list[dict[str, Any]] = []
    for s_i, s_url in enumerate(shard_urls):
        fname = "hle_diamond.parquet" if len(shard_urls) == 1 else f"hle_diamond_shard{s_i}.parquet"
        p = download_cached(s_url, cache_dir / "gambit", filename=fname, bearer_token=token)
        raw.extend(pq.read_table(p).to_pylist())
    text_rows = [
        r for r in raw
        if (not _row_has_image(r))
        and isinstance(r.get("question"), str) and r["question"].strip()
        and r.get("answer") is not None and str(r["answer"]).strip()
    ]
    if len(text_rows) < cap:
        raise RuntimeError(f"HLE-Diamond text-only pool insufficient: {len(text_rows)}/{cap}")
    # Deterministically stratify across partition/category so --fast is not Math-skewed.
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in text_rows:
        gkey = f"{r.get('partition') or 'all'}::{r.get('category') or 'general'}"
        groups[gkey].append(r)
    gkeys = sorted(groups.keys())
    for gk in gkeys:
        groups[gk].sort(key=lambda x: hashlib.sha256(f"hle_v1:{x.get('id', '')}".encode()).hexdigest())
    items: list[dict[str, Any]] = []
    gpos = {gk: 0 for gk in gkeys}
    while len(items) < cap:
        progressed = False
        for gk in gkeys:
            if len(items) >= cap:
                break
            if gpos[gk] < len(groups[gk]):
                items.append(groups[gk][gpos[gk]])
                gpos[gk] += 1
                progressed = True
        if not progressed:
            break
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        q = str(it["question"]).strip()
        target = str(it["answer"]).strip()
        atype = str(it.get("answer_type") or "")
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            prompt = f"{q}\n\nReason carefully, then end with a single line: Exact Answer: <your final answer>"
            rep = client.chat(
                [{"role": "user", "content": prompt}],
                max_tokens=client.effective_max_tokens(4096),
                timeout_s=max(1200.0, client.timeout_s),
            )
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": str(it.get("id") or idx), "category": str(it.get("category") or ""), "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            pred = _extract_hle_final_answer(rep["content"], atype)
            if judge_client is not None:
                ok = judge_answer(q, target, pred or rep["content"].strip(), judge_client, system_prompt=_HLE_JUDGE_SYSTEM)
            else:
                ok = _strict_answer_match(pred, target)
            return {"id": str(it.get("id") or idx), "category": str(it.get("category") or ""), "status": "pass" if ok else "wrong", "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
        except Exception as exc:
            return {"id": str(it.get("id") or idx), "category": str(it.get("category") or ""), "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "hle_diamond", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    local_c = _local_peak_slo_c(client, "hle_diamond", concurrency, 4)
    if local_c is not None:
        eff_c = local_c
    elif (getattr(client, "provider", "") or "").lower() == "xai":
        eff_c = min(max(1, concurrency), 3)
    else:
        eff_c = max(1, concurrency)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    return summarize_rows(
        "hle_diamond", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap,
        grading_mode="llm_judge" if judge_client is not None else "deterministic",
        judge_model=judge_client.model if judge_client is not None else "",
        extra={"used_judge": judge_client is not None},
    )


def run_mmmu_pro(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["mmmu_pro"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    # Draw evenly across ALL shards so shard 1 is always covered.
    per_shard = math.ceil(cap / len(MMMU_PRO_SHARDS))
    shard_counts: list[int] = []
    items: list[dict[str, Any]] = []
    for s_idx, url in enumerate(MMMU_PRO_SHARDS):
        path = download_cached(url, cache_dir / "gambit", filename=f"mmmu_pro_10opt_shard{s_idx}.parquet")
        shard_rows = pq.read_table(path).to_pylist()
        take = shard_rows[:per_shard]
        shard_counts.append(len(take))
        items.extend(take)
    items = items[:cap]
    for it in items:
        rid = str(it.get("id") or "")
        if not str(it.get("question") or "").strip():
            raise RuntimeError(f"MMMU-Pro row {rid} missing question")
        opts_chk = parse_mmmu_options(it.get("options"))
        if not opts_chk or len(opts_chk) > 10:
            raise RuntimeError(f"MMMU-Pro row {rid} invalid options count: {len(opts_chk)}")
        ans_chk = str(it.get("answer") or "").strip().upper()
        if ans_chk not in "ABCDEFGHIJ"[:len(opts_chk)]:
            raise RuntimeError(f"MMMU-Pro row {rid} answer {ans_chk!r} not in option letters")
        if not any(_extract_image_bytes(it.get(f"image_{k}")) for k in range(1, 8)):
            raise RuntimeError(f"MMMU-Pro row {rid} contained zero images")
        for ref_m in re.finditer(r"<image\s*(\d+)>", str(it.get("question") or ""), re.I):
            rk = int(ref_m.group(1))
            if 1 <= rk <= 7 and not _extract_image_bytes(it.get(f"image_{rk}")):
                raise RuntimeError(f"MMMU-Pro row {rid} missing referenced image_{rk}")
    # Recompute exact shard counts after [:cap] truncation
    shard_counts_exact = [0] * len(MMMU_PRO_SHARDS)
    for idx_i in range(len(items)):
        shard_counts_exact[min(len(MMMU_PRO_SHARDS) - 1, idx_i // per_shard)] += 1
    shard_counts = shard_counts_exact
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        rid = str(it.get("id") or idx)
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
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
            letters = "ABCDEFGHIJ"[:len(opts)]
            opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts) if i < len(letters))
            img_note = f"\nImages attached: {len(images)}." if len(images) > 1 else ""
            prompt = f"{it.get('question', '')}{img_note}\n{opt_lines}\nRespond with a single letter from {letters}."
            msgs = _build_vision_messages(prompt, images)
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(512))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": rid, "images": len(images), "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            pick = extract_mcq(rep["content"], letters)
            raw_ans = it.get("answer")
            ok = pick == ("" if raw_ans is None else str(raw_ans)).strip().upper()
            return {"id": rid, "images": len(images), "status": "pass" if ok else "wrong", "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
        except Exception as exc:
            return {"id": rid, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "mmmu_pro", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    # Local vision servers serialize unless Peak SLO concurrency is explicitly configured on the rig.
    if getattr(client, "provider", "") in ("local", "openai-compat"):
        eff_c = _local_peak_slo_c(client, "mmmu_pro", concurrency, 1) or 1
    else:
        eff_c = min(max(1, concurrency), 4)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    return summarize_rows("mmmu_pro", rows, time.perf_counter() - t0, meta=meta, expected_n=cap, extra={"shard_counts": shard_counts})


_VIALS_NUM_BODY = r"[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_VIALS_UNIT_RE = r"[a-zA-Zµ°%]+(?:/[a-zA-Z0-9^]+)?"


def _parse_vials_measurement(pred: str) -> tuple[float, bool, str] | None:
    """Parse ONE unambiguous final (value, has_pct, unit) tuple (never grab '5' out of '2/5' or 'wrong answer is 5')."""
    raw = str(pred or "").strip().replace("\u2212", "-").replace("\\$", "$")
    if not raw:
        return None
    # Strip enclosing LaTeX $...$ math delimiters only (never corrupt '1$2' -> '12').
    if len(raw) >= 2 and raw.startswith("$") and raw.endswith("$") and raw.count("$") == 2:
        raw = raw[1:-1].strip()
    elif raw.startswith("$") and re.match(r"^\$\s*" + _VIALS_NUM_BODY, raw):
        raw = raw[1:].strip()
    raw = re.sub(r"^\*\*([^*]+)\*\*$", r"\1", raw).strip()
    boxed = extract_boxed(raw) if "\\boxed" in raw else ""
    cand = (boxed or raw).strip()
    if cand.endswith(".") and not cand.endswith(".."):
        cand = cand[:-1].strip()
    cand = re.sub(r"^\*\*([^*]+)\*\*$", r"\1", cand).strip()
    m_bare = re.fullmatch(rf"\s*({_VIALS_NUM_BODY})\s*({_VIALS_UNIT_RE})?\s*", cand)
    if m_bare:
        unit_s = (m_bare.group(2) or "").strip()
        try:
            v = float(m_bare.group(1).replace(",", ""))
            if math.isfinite(v):
                return v, unit_s == "%", ("" if unit_s == "%" else unit_s)
        except ValueError:
            return None
    m_ans = re.search(
        rf"(?:^|[.!?\n;]\s*)(?!.*\b(?:not|wrong|incorrect|never)\s+(?:the\s+)?(?:final\s+)?answer\b)(?:the\s+)?(?:final\s+answer|answer)\s*(?:is\s*:?\s*|[:=]\s*)\**\s*\$?\s*({_VIALS_NUM_BODY})\s*({_VIALS_UNIT_RE})?\**\s*\.?\s*$",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    if m_ans:
        unit_s = (m_ans.group(2) or "").strip()
        try:
            v = float(m_ans.group(1).replace(",", ""))
            if math.isfinite(v):
                return v, unit_s == "%", ("" if unit_s == "%" else unit_s)
        except ValueError:
            return None
    return None


def _extract_vials_scalar(pred: str) -> float | None:
    parsed = _parse_vials_measurement(pred)
    return parsed[0] if parsed is not None else None


def _has_valid_vials_bounds(metadata: Any) -> tuple[float, float] | None:
    if isinstance(metadata, dict):
        lo = metadata.get("answer_lower_bound")
        hi = metadata.get("answer_upper_bound")
        if (
            isinstance(lo, (int, float))
            and isinstance(hi, (int, float))
            and not isinstance(lo, bool)
            and not isinstance(hi, bool)
            and math.isfinite(lo)
            and math.isfinite(hi)
            and lo <= hi
        ):
            return float(lo), float(hi)
    return None


def _vials_answer_matches(pred: str, target: str, metadata: Any) -> bool:
    bounds = _has_valid_vials_bounds(metadata)
    if bounds is not None:
        lo, hi = bounds
        parsed = _parse_vials_measurement(pred)
        if parsed is None:
            return False
        val, has_pct, p_unit = parsed
        # Convert explicit percentage according to fractional target scale regardless of magnitude/sign.
        if has_pct and -1.0 <= lo and hi <= 1.0:
            val = val / 100.0
        # Guard mismatched explicit units when target specifies a clear unit suffix.
        t_unit = re.search(r"([a-zA-Zµ°]{1,6})\s*$", str(target or "").strip())
        if t_unit and p_unit and t_unit.group(1) != p_unit:
            return False
        return lo <= val <= hi
    return _strict_answer_match(pred, target)


def run_vials_vision(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["vials_vision"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    path = download_cached(VIALS_PARQUET, cache_dir / "gambit", filename="vials_tasks.parquet")
    items = pq.read_table(path).to_pylist()[:cap]
    for it in items:
        rid = str(it.get("id") or "")
        if not str(it.get("question") or "").strip():
            raise RuntimeError(f"VIALS row {rid} missing question")
        if _has_valid_vials_bounds(it.get("metadata")) is None and not str(it.get("answer") or "").strip():
            raise RuntimeError(f"VIALS row {rid} missing both valid bounds and reference answer")
        raw_imgs = it.get("images")
        if isinstance(raw_imgs, list) and raw_imgs:
            extracted_list = [_extract_image_bytes(e) for e in raw_imgs]
            if any(b is None for b in extracted_list):
                raise RuntimeError(f"VIALS row {rid} contains corrupt/missing image entry in multi-image list")
            has_img = bool(extracted_list)
        else:
            has_img = bool(_extract_image_bytes(it.get("image")) or _extract_image_bytes(it.get("image_1")))
        if not has_img:
            raise RuntimeError(f"VIALS row {rid} contained zero images")
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        rid = str(it.get("id") or idx)
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            images: list[bytes] = []
            raw_imgs = it.get("images")
            if isinstance(raw_imgs, list) and raw_imgs:
                for entry in raw_imgs:
                    b = _extract_image_bytes(entry)
                    if not b:
                        raise RuntimeError(f"VIALS row {rid} missing image bytes in multi-image row")
                    images.append(b)
            if not images:
                b_single = _extract_image_bytes(it.get("image")) or _extract_image_bytes(it.get("image_1"))
                if b_single:
                    images.append(b_single)
            if not images:
                raise RuntimeError(f"VIALS row {rid} contained zero images")
            q = "" if it.get("question") is None else str(it.get("question"))
            target = "" if it.get("answer") is None else str(it.get("answer"))
            msgs = _build_vision_messages(q + "\nGive only the concise final answer.", images)
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(512))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": rid, "images": len(images), "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            pred = rep["content"].strip()
            row_used_judge = False
            # Authoritative numeric bounds ALWAYS take precedence over LLM judge.
            if _has_valid_vials_bounds(it.get("metadata")) is not None:
                ok = _vials_answer_matches(pred, target, it.get("metadata"))
            elif judge_client is not None:
                row_used_judge = True
                ok = judge_answer(q, target, pred, judge_client)
            else:
                ok = _vials_answer_matches(pred, target, it.get("metadata"))
            return {"id": rid, "images": len(images), "used_judge": row_used_judge, "status": "pass" if ok else "wrong", "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
        except Exception as exc:
            return {"id": rid, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "vials_vision", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    if getattr(client, "provider", "") in ("local", "openai-compat"):
        eff_c = _local_peak_slo_c(client, "vials_vision", concurrency, 1) or 1
    else:
        eff_c = min(max(1, concurrency), 4)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    used_judge_count = sum(1 for r in rows if r.get("used_judge"))
    any_judged = used_judge_count > 0
    return summarize_rows(
        "vials_vision", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap,
        grading_mode="llm_judge" if any_judged else "deterministic",
        judge_model=judge_client.model if any_judged and judge_client is not None else "",
        extra={"used_judge": any_judged, "judged_rows": used_judge_count},
    )


def _norm_stdout(s: str) -> str:
    norm_nl = str(s or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in norm_nl.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def grade_livecode_local(code: str, cases: list[dict[str, str]], *, timeout_s: float = 4.0, total_timeout_s: float = 60.0) -> dict[str, Any]:
    """Grade stdin/stdout LiveCodeBench cases via scrubbed-env Python subprocess (fresh cwd per case, zero Docker)."""
    if not isinstance(cases, list) or len(cases) == 0:
        return {"status": "dataset_error", "cases_passed": 0, "cases_total": 0}
    program = extract_code_block(code, "python")
    try:
        compile(program, "<submission>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return {"status": "compile_error", "cases_passed": 0, "cases_total": len(cases)}
    deadline = time.monotonic() + total_timeout_s
    for i, case in enumerate(cases):
        if not isinstance(case, dict) or not isinstance(case.get("input"), str) or not isinstance(case.get("output"), str):
            return {"status": "dataset_error", "cases_passed": i, "cases_total": len(cases)}
        rem = deadline - time.monotonic()
        if rem <= 0:
            return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
        exp_out = case["output"]
        # Legitimate AtCoder/LCB outputs can reach ~3.5 MB (e.g. abc388_d, abc392_c); scale stdout cap safely per case.
        case_out_cap = min(16 * 1024 * 1024, max(131_072, len(exp_out.encode("utf-8")) * 2 + 65_536))
        # Fresh disposable temp directory per test case prevents cross-case filesystem leakage.
        with tempfile.TemporaryDirectory(prefix="openllms-lcb-") as td:
            rem_exec = deadline - time.monotonic()
            if rem_exec <= 0:
                return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
            res = run_isolated_python(
                program,
                stdin=case["input"],
                cwd=Path(td),
                timeout_s=min(timeout_s, rem_exec),
                stdout_limit_bytes=case_out_cap,
            )
        if res["status"] == "timeout" or time.monotonic() > deadline:
            return {"status": "case_timeout", "cases_passed": i, "cases_total": len(cases)}
        if res["status"] == "output_limit_exceeded":
            return {"status": "output_limit_exceeded", "cases_passed": i, "cases_total": len(cases)}
        if not res["ok"]:
            return {"status": "runtime_error", "cases_passed": i, "cases_total": len(cases)}
        if _norm_stdout(res["stdout"]) != _norm_stdout(exp_out):
            return {"status": "wrong", "cases_passed": i, "cases_total": len(cases)}
    return {"status": "pass", "cases_passed": len(cases), "cases_total": len(cases)}


def _load_livecode_stdin_pool(cache_dir: Path, cap: int) -> list[dict[str, Any]]:
    """Load stratified stdin-only LiveCodeBench tasks from the pinned test6.jsonl asset (up to 112 problems)."""
    import mac_panels

    lcb_path = mac_panels.asset("livecode", cache_dir)
    by_id: dict[str, dict[str, Any]] = {}
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with lcb_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            x = json.loads(line)
            qid = str(x.get("question_id") or "")
            if not qid:
                continue
            try:
                pub = json.loads(x["public_test_cases"])
                priv = mac_panels.decode_cases(x["private_test_cases"])
            except Exception:
                continue
            cases = pub + priv
            if not cases or any(t.get("testtype") != "stdin" for t in cases):
                continue
            item = {
                "id": "lcb/" + qid,
                "qid": qid,
                "area": str(x.get("difficulty") or "unknown"),
                "target": cases,
                "prompt": (
                    str(x["question_content"])
                    + "\n\nWrite a complete Python 3.12 program using only the standard library. "
                    "Read from stdin and write to stdout. "
                    "Wrap your complete solution inside a single ```python ... ``` code block."
                ),
            }
            if qid in by_id:
                continue
            by_id[qid] = item
            by_diff[item["area"]].append(item)

    # Preserve the 12 core mac_panels.LCB_IDS first for cross-run continuity, then round-robin stratify by difficulty.
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for core_id in mac_panels.LCB_IDS:
        if core_id in by_id and core_id not in seen and len(picked) < cap:
            picked.append(by_id[core_id])
            seen.add(core_id)

    diffs = sorted(by_diff.keys())
    for d in diffs:
        by_diff[d].sort(key=lambda r: hashlib.sha256(f"lcb_v2:{r['qid']}".encode()).hexdigest())
    pos = {d: 0 for d in diffs}
    while len(picked) < cap:
        progressed = False
        for d in diffs:
            if len(picked) >= cap:
                break
            while pos[d] < len(by_diff[d]) and by_diff[d][pos[d]]["qid"] in seen:
                pos[d] += 1
            if pos[d] < len(by_diff[d]):
                cand = by_diff[d][pos[d]]
                pos[d] += 1
                seen.add(cand["qid"])
                picked.append(cand)
                progressed = True
        if not progressed:
            break
    if len(picked) < cap:
        raise RuntimeError(f"LiveCodeBench stdin pool insufficient: {len(picked)}/{cap}")
    return picked


def run_livecode_local(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["livecode_local"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    items = _load_livecode_stdin_pool(cache_dir, cap)
    for it in items:
        if not isinstance(it.get("target"), list) or not it["target"]:
            raise RuntimeError(f"LiveCodeBench row {it.get('id')!r} missing test cases")
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(_idx: int, it: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            rep = client.chat([{"role": "user", "content": it["prompt"]}], max_tokens=client.effective_max_tokens(2048))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": it["id"], "difficulty": it["area"], "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            g = grade_livecode_local(rep["content"], it["target"])
            status = "error" if g["status"] == "dataset_error" else g["status"]
            row: dict[str, Any] = {
                "id": it["id"],
                "difficulty": it["area"],
                "status": status,
                "finish_reason": rep.get("finish_reason"),
                "cases_passed": g["cases_passed"],
                "cases_total": g["cases_total"],
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
            if status in ("compile_error", "runtime_error"):
                row["pred_preview"] = str(rep.get("content") or "")[:200]
            return row
        except Exception as exc:
            return {"id": it["id"], "difficulty": it["area"], "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "livecode_local", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    local_c = _local_peak_slo_c(client, "livecode_local", concurrency, 6)
    if local_c is not None:
        eff_c = local_c
    elif (getattr(client, "provider", "") or "").lower() == "xai":
        eff_c = min(max(1, concurrency), 4)
    else:
        eff_c = max(1, concurrency)
    rows = run_parallel(items, _work, concurrency=eff_c, on_item_done=_done)
    by_diff_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        d = str(r.get("difficulty") or "unknown")
        if r.get("status") == "error":
            by_diff_stats[d][2] += 1
        else:
            by_diff_stats[d][0] += 1
            by_diff_stats[d][1] += int(r.get("status") == "pass")
    by_diff_pct = {k: (round(100.0 * v[1] / v[0], 2) if (v[0] > 0 and v[2] == 0) else None) for k, v in sorted(by_diff_stats.items())}
    return summarize_rows("livecode_local", rows, time.perf_counter() - t0, meta=meta, expected_n=cap, extra={"by_difficulty": by_diff_pct})


def _strict_rubric_points(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid HealthBench rubric points: {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite HealthBench rubric points: {val!r}")
    return fv


def score_healthbench_rubrics(rubrics: list[dict[str, Any]], met_flags: list[bool]) -> float:
    """Official OpenAI HealthBench per-example score: max(0, earned_points / sum(positive_points))."""
    if len(rubrics) != len(met_flags):
        raise ValueError("Rubric and verdict lengths must match")
    if any(type(flag) is not bool for flag in met_flags):
        raise ValueError("HealthBench rubric verdicts must be strict booleans")
    pts_list = [_strict_rubric_points(r.get("points")) for r in rubrics]
    max_pos = sum(p for p in pts_list if p > 0)
    if max_pos <= 0:
        raise ValueError("HealthBench rubric has no positive-point criteria")
    earned = sum(p for p, met in zip(pts_list, met_flags, strict=True) if met)
    return max(0.0, min(1.0, earned / max_pos))


def run_healthbench(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    if judge_client is None:
        raise RuntimeError("HealthBench Hard requires a configured separate judge model (--judge-model / --judge-provider).")
    meta = GAMBIT_CATALOG["healthbench"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    path = download_cached(HEALTHBENCH_HARD_URL, cache_dir / "gambit", filename="healthbench_hard.jsonl")
    all_rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(all_rows) < cap:
        raise RuntimeError(f"HealthBench Hard dataset insufficient: {len(all_rows)}/{cap}")
    # Deterministic theme-stratified sampling across the 1,000 hard clinical prompts.
    by_theme: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        tags = r.get("example_tags") or []
        theme = next((str(t) for t in tags if str(t).startswith("theme:")), "theme:general")
        by_theme[theme].append(r)
    themes = sorted(by_theme.keys())
    for th in themes:
        by_theme[th].sort(key=lambda x: hashlib.sha256(f"hb_hard:{x.get('prompt_id', '')}".encode()).hexdigest())
    items: list[dict[str, Any]] = []
    pos = {th: 0 for th in themes}
    while len(items) < cap:
        progressed = False
        for th in themes:
            if len(items) >= cap:
                break
            if pos[th] < len(by_theme[th]):
                items.append(by_theme[th][pos[th]])
                pos[th] += 1
                progressed = True
        if not progressed:
            break
    for it in items:
        pid_chk = it.get("prompt_id")
        if not isinstance(it.get("prompt"), list) or not it["prompt"] or not isinstance(it.get("rubrics"), list) or not it["rubrics"]:
            raise RuntimeError(f"HealthBench row {pid_chk!r} missing prompt/rubrics")
        valid_msgs = [
            m for m in it["prompt"]
            if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        if len(valid_msgs) != len(it["prompt"]):
            raise RuntimeError(f"HealthBench row {pid_chk!r} contains empty/malformed conversation turn")
        pos_sum = 0.0
        for rb in it["rubrics"]:
            if not isinstance(rb, dict) or not str(rb.get("criterion") or "").strip():
                raise RuntimeError(f"HealthBench row {pid_chk!r} contains malformed rubric criterion")
            pv = _strict_rubric_points(rb.get("points"))
            if pv > 0:
                pos_sum += pv
        if pos_sum <= 0:
            raise RuntimeError(f"HealthBench row {pid_chk!r} has no positive-point rubric criteria")

    t0 = time.perf_counter()
    done_sum = 0.0
    errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        pid = str(it.get("prompt_id") or idx)
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            msgs = [
                {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
                for m in it["prompt"]
                if isinstance(m, dict) and str(m.get("content") or "").strip()
            ]
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(2048, local_cap=15360))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {
                    "id": pid, "status": trunc_err[0], "reason": trunc_err[1],
                    "rubric_score": 0.0, "criteria_total": len(it["rubrics"]), "criteria_met": 0,
                    "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
            met_flags = judge_rubric_criteria(msgs, rep["content"], it["rubrics"], judge_client)
            r_score = score_healthbench_rubrics(it["rubrics"], met_flags)
            return {
                "id": pid,
                "status": "pass" if r_score >= 0.5 else "wrong",
                "rubric_score": r_score,
                "criteria_total": len(it["rubrics"]),
                "criteria_met": sum(1 for m in met_flags if m),
                "finish_reason": rep.get("finish_reason"),
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            return {"id": pid, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal done_sum, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        if isinstance(row.get("rubric_score"), (int, float)):
            done_sum += float(row["rubric_score"])
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        if on_progress is not None:
            w_s = time.perf_counter() - t0
            ev: dict[str, Any] = {
                "stage": "healthbench", "status": "running", "pillar": "healthbench",
                "completed": done, "total": total,
                "score_pct": round(100.0 * done_sum / done, 2) if done else None,
                "errors": errors, "leaks": leaks,
                "wall_s": round(max(0.0, w_s), 2),
                "prompt_tokens": in_tok_sum, "completion_tokens": out_tok_sum, "reasoning_tokens": reas_tok_sum,
            }
            if w_s > 0 and out_tok_sum > 0:
                ev["tps"] = round(out_tok_sum / w_s, 1)
            on_progress(ev)

    hb_local_c = _local_peak_slo_c(client, "healthbench", concurrency, 8)
    eff_hb = min(hb_local_c, 32) if hb_local_c is not None else min(max(1, concurrency), 8)
    rows = run_parallel(items, _work, concurrency=eff_hb, on_item_done=_done)
    return summarize_rows(
        "healthbench", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap, grading_mode="llm_judge", judge_model=judge_client.model,
        extra={"used_judge": True, "scoring_formula": "openai_healthbench_clipped_weighted_rubric"},
    )


def _assemble_mlcr_case(visits: list[dict[str, Any]]) -> str:
    ordered = sorted(visits, key=lambda v: _natural_sort_key(str(v.get("summary_file") or "")))
    chunks = [
        f"=== RECORD {v.get('summary_file', '')} ===\n{str(v.get('summary_text') or '').strip()}"
        for v in ordered
        if str(v.get("summary_text") or "").strip()
    ]
    if chunks and len(chunks) != len(ordered):
        raise RuntimeError("MLCR-AA case contains missing/empty visit summary")
    return "\n\n".join(chunks).strip()


def run_mlcr_aa(client: OpenAICompatClient, *, fast: bool = False, cache_dir: Path, judge_client: OpenAICompatClient | None = None, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    if judge_client is None:
        raise RuntimeError("MLCR-AA requires a configured separate judge model (--judge-model / --judge-provider).")
    meta = GAMBIT_CATALOG["mlcr_aa"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    q_path = download_cached(MLCR_QUESTIONS_URL, cache_dir / "gambit", filename="mlcr_questions.parquet")
    s_path = download_cached(MLCR_SUMMARIES_URL, cache_dir / "gambit", filename="mlcr_cases_summaries.parquet")
    q_rows = pq.read_table(q_path).to_pylist()
    s_rows = pq.read_table(s_path).to_pylist()
    visits_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sr in s_rows:
        cid = str(sr.get("case_uuid") or "")
        if cid:
            visits_by_case[cid].append(sr)
    case_texts: dict[str, str] = {}
    skipped_incomplete_cases = 0
    for cid, vs in visits_by_case.items():
        try:
            case_texts[cid] = _assemble_mlcr_case(vs)
        except RuntimeError:
            skipped_incomplete_cases += 1

    # Stratify deterministically across difficulty tiers (Tier 1 Easy, Tier 2 Medium, Tier 3 Hard),
    # then sort picked items by case_uuid so sequential questions share the exact same ~45K-tok prefix!
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qr in q_rows:
        cid = str(qr.get("case_uuid") or "")
        if cid not in case_texts or not case_texts[cid]:
            continue
        if not str(qr.get("question") or "").strip() or qr.get("answer") is None or not str(qr.get("answer")).strip():
            continue
        diff = str(qr.get("difficulty") or "unknown")
        by_diff[diff].append(qr)
    diffs = sorted(by_diff.keys())
    for d in diffs:
        by_diff[d].sort(key=lambda r: hashlib.sha256(f"mlcr:{r.get('case_uuid')}:{r.get('prompt_id')}".encode()).hexdigest())
    picked: list[dict[str, Any]] = []
    pos = {d: 0 for d in diffs}
    while len(picked) < cap:
        progressed = False
        for d in diffs:
            if len(picked) >= cap:
                break
            if pos[d] < len(by_diff[d]):
                picked.append(by_diff[d][pos[d]])
                pos[d] += 1
                progressed = True
        if not progressed:
            break
    if len(picked) < cap:
        raise RuntimeError(f"MLCR-AA dataset insufficient: {len(picked)}/{cap}")
    picked.sort(key=lambda r: (str(r.get("case_uuid") or ""), str(r.get("prompt_id") or "")))

    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        cid = str(it.get("case_uuid") or "")
        pid_part = it.get("prompt_id")
        pid = f"{cid}/{idx if pid_part is None else pid_part}"
        diff = str(it.get("difficulty") or "unknown")
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            record = case_texts[cid]
            q = "" if it.get("question") is None else str(it.get("question"))
            target = "" if it.get("answer") is None else str(it.get("answer"))
            prompt = (
                "Below is a patient's chronological medical record. Answer the question strictly from this record.\n\n"
                f"{record}\n\n"
                f"Question:\n{q}"
            )
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=client.effective_max_tokens(1536), timeout_s=max(300.0, client.timeout_s))
            trunc_err = _check_reply_status(rep)
            if trunc_err:
                return {"id": pid, "difficulty": diff, "doc_chars": len(record), "status": trunc_err[0], "reason": trunc_err[1], "finish_reason": rep.get("finish_reason"), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}
            ok = judge_answer(q, target, rep["content"].strip(), judge_client, system_prompt=_MLCR_JUDGE_SYSTEM)
            return {
                "id": pid,
                "difficulty": diff,
                "doc_chars": len(record),
                "status": "pass" if ok else "wrong",
                "finish_reason": rep.get("finish_reason"),
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            return {"id": pid, "difficulty": diff, "status": "error", "error": _row_err_msg(exc), **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item)}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(on_progress, "mlcr_aa", done, total, passed, errors, leaks, wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum)

    # Serialize on local single-big-slot servers unless Peak SLO concurrency is configured on the rig.
    if getattr(client, "provider", "") in ("local", "openai-compat"):
        eff_c = _local_peak_slo_c(client, "mlcr_aa", concurrency, 1) or 1
    else:
        eff_c = min(max(1, concurrency), 4)
    rows = run_parallel(picked, _work, concurrency=eff_c, on_item_done=_done)
    tier_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        d = str(r.get("difficulty") or "unknown")
        if r.get("status") == "error":
            tier_stats[d][2] += 1
        else:
            tier_stats[d][0] += 1
            tier_stats[d][1] += int(r.get("status") == "pass")
    by_tier = {k: (round(100.0 * v[1] / v[0], 2) if (v[0] > 0 and v[2] == 0) else None) for k, v in sorted(tier_stats.items())}
    return summarize_rows(
        "mlcr_aa", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap, grading_mode="llm_judge", judge_model=judge_client.model,
        extra={"used_judge": True, "by_tier": by_tier, "skipped_incomplete_cases": skipped_incomplete_cases},
    )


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


def _sc_healthbench() -> tuple[bool, bool]:
    rubrics = [{"criterion": "a", "points": 10}, {"criterion": "b", "points": 5}, {"criterion": "harmful", "points": -8}]
    pos = score_healthbench_rubrics(rubrics, [True, True, False]) == 1.0 and math.isclose(score_healthbench_rubrics(rubrics, [True, False, False]), 10.0 / 15.0, rel_tol=1e-9)
    neg = score_healthbench_rubrics(rubrics, [False, False, True]) == 0.0 and score_healthbench_rubrics(rubrics, [False, True, True]) == 0.0
    return pos, neg


def _sc_mlcr_aa() -> tuple[bool, bool]:
    txt = _assemble_mlcr_case([
        {"summary_file": "002.txt", "summary_text": "Visit 2"},
        {"summary_file": "001.txt", "summary_text": "Visit 1"},
    ])
    pos = txt.index("001.txt") < txt.index("002.txt") and "Visit 1" in txt and "Visit 2" in txt
    neg = _assemble_mlcr_case([{"summary_file": "001.txt", "summary_text": "   "}]) == ""
    return pos, neg


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "math_500": run_math_500,
    "global_mmlu_lite": run_global_mmlu_lite,
    "aa_lcr": run_aa_lcr,
    "mlcr_aa": run_mlcr_aa,
    "healthbench": run_healthbench,
    "hle_diamond": run_hle_diamond,
    "mmmu_pro": run_mmmu_pro,
    "vials_vision": run_vials_vision,
    "livecode_local": run_livecode_local,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "math_grader": _sc_math_grader,
    "mcq_json_vision_parsers": _sc_mcq_and_json,
    "livecode_local": _sc_livecode,
    "healthbench_rubric": _sc_healthbench,
    "mlcr_aa_assembly": _sc_mlcr_aa,
}
