"""Canonical catalog of verified zero-Docker Full Gambit benchmark stages."""
from __future__ import annotations

from typing import Any

GAMBIT_CATALOG: dict[str, dict[str, Any]] = {
    "math_500": {
        "id": "math_500", "name": "MATH-500", "family": "Math & Science",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 500, "fast_n": 50, "aa_counterpart": "MATH-500",
        "description": "HuggingFaceH4/MATH-500 competition math with tuple-safe boxed/numeric/sqrt grading.",
    },
    "global_mmlu_lite": {
        "id": "global_mmlu_lite", "name": "Global-MMLU-Lite", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 300, "fast_n": 75, "aa_counterpart": "Global-MMLU-Lite",
        "description": "Multilingual MMLU stratified across 15 verified languages (parquet via pyarrow).",
    },
    "aa_lcr": {
        "id": "aa_lcr", "name": "AA-LCR v1.1 (Long Context)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 100, "fast_n": 15, "aa_counterpart": "AA-LCR v1.1",
        "description": "~100K-token multi-document reasoning assembled from AA-LCR_extracted-text.zip.",
    },
    "hle_diamond": {
        "id": "hle_diamond", "name": "HLE-Diamond (HF Token)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": True,
        "default_n": 200, "fast_n": 25, "aa_counterpart": "HLE-Diamond",
        "description": "Gated CAIS HLE-Diamond text slice (requires authorized HF_TOKEN; fails fast if unset).",
    },
    "mmmu_pro": {
        "id": "mmmu_pro", "name": "MMMU-Pro (Vision)", "family": "Visual Coding & 3D",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "default_n": 100, "fast_n": 20, "aa_counterpart": "MMMU-Pro",
        "description": "Multimodal 10-option college-level image MCQ across both parquet shards & all images.",
    },
    "vials_vision": {
        "id": "vials_vision", "name": "VIALS-AA (Vision Science)", "family": "Visual Coding & 3D",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "default_n": 80, "fast_n": 16, "aa_counterpart": "VIALS-AA",
        "description": "Scientific image reasoning tasks with multi-image structs and numeric range bounds.",
    },
    "livecode_local": {
        "id": "livecode_local", "name": "LiveCodeBench (Local Sandbox)", "family": "Coding & Terminal",
        "provenance": "local_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 6, "aa_counterpart": "LiveCodeBench",
        "description": "Pinned LiveCodeBench problems graded via isolated Python subprocess (zero Docker).",
    },
    "voxel_worlds_re": {
        "id": "voxel_worlds_re", "name": "Voxel Worlds 3D Showcase (8)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "AA-3D v2 / Voxel Race 8W",
        "description": "8 standalone Three.js WebGL voxel worlds with Node JS syntax check & click-to-load gallery.",
    },
}


def list_stages() -> list[dict[str, Any]]:
    return [dict(v) for v in GAMBIT_CATALOG.values()]


def get_stage_runner(stage_id: str):
    if stage_id not in GAMBIT_CATALOG:
        raise KeyError(f"Unknown Full Gambit stage: {stage_id!r}")
    from . import upstream_public, visual_coding

    for mod in (upstream_public, visual_coding):
        runners = getattr(mod, "RUNNERS", {})
        if stage_id in runners:
            return runners[stage_id]
    raise KeyError(f"No runner registered for {stage_id!r}")


def get_self_checks() -> dict[str, Any]:
    from . import upstream_public, visual_coding

    checks: dict[str, Any] = {}
    for mod in (upstream_public, visual_coding):
        checks.update(getattr(mod, "SELF_CHECKS", {}))
    return checks
