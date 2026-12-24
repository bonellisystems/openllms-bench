"""Canonical catalog of verified zero-Docker Full Gambit benchmark stages."""
from __future__ import annotations

from typing import Any

GAMBIT_CATALOG: dict[str, dict[str, Any]] = {
    "math_500": {
        "id": "math_500", "name": "MATH-500", "family": "Math & Science",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 500, "fast_n": 100, "aa_counterpart": "MATH-500",
        "description": "HuggingFaceH4/MATH-500 competition math with tuple-safe boxed/numeric/sqrt grading.",
    },
    "global_mmlu_lite": {
        "id": "global_mmlu_lite", "name": "Global-MMLU-Lite", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 300, "fast_n": 150, "aa_counterpart": "Global-MMLU-Lite",
        "description": "Multilingual MMLU stratified across 15 verified languages (parquet via pyarrow).",
    },
    "aa_lcr": {
        "id": "aa_lcr", "name": "AA-LCR v1.1 (Long Context)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "optional_judge": True, "requires_hf_token": False,
        "default_n": 100, "fast_n": 50, "aa_counterpart": "AA-LCR v1.1",
        "description": "~100K-token multi-document reasoning assembled from AA-LCR_extracted-text.zip.",
    },
    "mlcr_aa": {
        "id": "mlcr_aa", "name": "MLCR-AA (Medical Long Context)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "default_n": 100, "fast_n": 40, "aa_counterpart": "MLCR-AA",
        "description": "Wisedocs/mlcr-dataset multi-visit clinical records (30K-65K tok) stratified across Tiers 1-3.",
    },
    "healthbench": {
        "id": "healthbench", "name": "HealthBench Hard (Clinical Rubric)", "family": "Math & Science",
        "provenance": "upstream_public", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "default_n": 100, "fast_n": 40, "aa_counterpart": "HealthBench Professional",
        "description": "OpenAI HealthBench Hard clinical conversations graded against weighted positive/negative rubrics.",
    },
    "hle_diamond": {
        "id": "hle_diamond", "name": "HLE-Diamond (HF Token)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "optional_judge": True, "requires_hf_token": True,
        "default_n": 200, "fast_n": 50, "aa_counterpart": "HLE-Diamond",
        "description": "Gated CAIS HLE-Diamond text slice (requires authorized HF_TOKEN; fails fast if unset).",
    },
    "mmmu_pro": {
        "id": "mmmu_pro", "name": "MMMU-Pro (Vision)", "family": "Visual Coding & 3D",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "default_n": 200, "fast_n": 60, "aa_counterpart": "MMMU-Pro",
        "description": "Multimodal 10-option college-level image MCQ across both parquet shards & all images.",
    },
    "vials_vision": {
        "id": "vials_vision", "name": "VIALS-AA (Vision Science)", "family": "Visual Coding & 3D",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "optional_judge": True, "requires_hf_token": False,
        "default_n": 161, "fast_n": 60, "aa_counterpart": "VIALS-AA",
        "description": "Scientific image reasoning tasks with multi-image structs and numeric range bounds.",
    },
    "livecode_local": {
        "id": "livecode_local", "name": "LiveCodeBench (Local Sandbox)", "family": "Coding & Terminal",
        "provenance": "local_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 100, "fast_n": 40, "aa_counterpart": "LiveCodeBench",
        "description": "Stratified LiveCodeBench stdin problems graded via isolated Python subprocess (zero Docker).",
    },
    "voxel_worlds_re": {
        "id": "voxel_worlds_re", "name": "Voxel Worlds 3D Showcase (8)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 8, "aa_counterpart": "AA-3D v2 / Voxel Race 8W",
        "description": "8 standalone Three.js WebGL voxel worlds verified in headless Chromium (zero errors, entropy, FPS, orbit/zoom) with hero/orbit/zoom gallery.",
    },
    "aa_3d_re": {
        "id": "aa_3d_re", "name": "AA-3D Interactive Scenes RE (12)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "optional_judge": True, "requires_hf_token": False,
        "default_n": 12, "fast_n": 8, "aa_counterpart": "AA-3D v2",
        "description": "12 interactive Three.js 3D experiences (7-line AA-3D v2 brief format) verified in headless Chromium WebGL with optional VLM screenshot rubric judge.",
    },
    "cyan_spaceport_3d": {
        "id": "cyan_spaceport_3d", "name": "Cyan Orbital Spaceport (3D Visual Check · 1)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "diagnostic_trait": True, "ungraded_visual": True,
        "default_n": 1, "fast_n": 1, "aa_counterpart": "Visual 3D Stress Showcase",
        "description": "Unscored pure-code Three.js visual check ('Cyan Orbital Spaceport' progressive reveal + one-shot cinematic flythrough). Always saves HTML & Chromium renders for visual inspection; excluded from IQ composites.",
    },
    "screenspot_pro": {
        "id": "screenspot_pro", "name": "ScreenSpot-Pro GUI Grounding (180)", "family": "Computer Use & GUI",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "default_n": 180, "fast_n": 60, "aa_counterpart": "GUI Grounding / Computer Use",
        "description": "Stratified likaixin/ScreenSpot-Pro professional desktop/CAD/IDE/Office screenshots with exact normalized [0..1000] bbox click grading.",
    },
    "browser_cua_re": {
        "id": "browser_cua_re", "name": "Browser CUA Gym RE (60)", "family": "Computer Use & GUI",
        "provenance": "open_reconstructed", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "requires_tools": True,
        "default_n": 60, "fast_n": 24, "aa_counterpart": "Computer Use / OSWorld-style GUI",
        "description": "60 screenshot-driven Playwright Chromium tasks across 6 GUI app families (tabs, scrollable table, Kanban drag-and-drop, calendar, invoice grid, occluded file manager).",
    },
    "swebench_verified_docker": {
        "id": "swebench_verified_docker", "name": "SWE-bench Verified (Docker · 50)", "family": "Coding & Terminal",
        "provenance": "docker_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "requires_docker": True, "requires_tools": True,
        "default_n": 50, "fast_n": 10, "aa_counterpart": "FrontierCode-AA 2.0 / SWE-bench Verified",
        "description": "Stratified princeton-nlp/SWE-bench_Verified real GitHub repo issues graded in offline official swebench Docker containers (FAIL_TO_PASS & PASS_TO_PASS).",
    },
    # --- Upstream Public AA Docker Workspace Suites ---
    "gdpval_docker": {
        "id": "gdpval_docker", "name": "GDPval-AA (Docker Workspace)", "family": "Agentic & Enterprise",
        "provenance": "docker_sandbox_public", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "requires_docker": True, "requires_tools": True,
        "default_n": 60, "fast_n": 12, "aa_counterpart": "GDPval-AA v2.1",
        "description": "openai/gdpval real-world deliverables built in an offline Docker workspace & graded via rubric_json.",
    },
    "aa_briefcase_lite": {
        "id": "aa_briefcase_lite", "name": "AA-Briefcase-Lite (Docker PE)", "family": "Agentic & Enterprise",
        "provenance": "docker_sandbox_public", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "requires_docker": True, "requires_tools": True,
        "default_n": 4, "fast_n": 2, "aa_counterpart": "AA-Briefcase v1.1",
        "description": "Official AA-Briefcase-Lite PE due-diligence tasks graded on 55 binary checks.jsonl criteria (pairwise excluded).",
    },
    "atlas_finance_docker": {
        "id": "atlas_finance_docker", "name": "ATLAS-Finance (Docker IB)", "family": "Agentic & Enterprise",
        "provenance": "docker_sandbox_public", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "requires_docker": True, "requires_tools": True,
        "default_n": 25, "fast_n": 8, "aa_counterpart": "ATLAS-Finance-AA",
        "description": "Investment-banking Excel/memo tasks from env-packs graded via section-gated rubrics.",
    },
    # --- Clean-Room Zero-Docker Open-RE Counterparts (strictly under Open-RE Avg) ---
    "analyst_agent_re": {
        "id": "analyst_agent_re", "name": "AA-AnalystAgent RE (60)", "family": "Math & Science",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "requires_tools": True,
        "default_n": 60, "fast_n": 18, "aa_counterpart": "AA-AnalystAgent",
        "description": "60 messy multi-table CSV/JSON/JSONL quantitative analysis tasks (dedup, joins, FX, splits, BOM, CUPED, sessions) with isolated Python tool loop.",
    },
    "automation_bench_re": {
        "id": "automation_bench_re", "name": "AutomationBench RE (60)", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "requires_tools": True,
        "default_n": 60, "fast_n": 20, "aa_counterpart": "AutomationBench-AA",
        "description": "60 multi-step SaaS policy-discovery, structuring, prompt-injection, security IR, and proration workflows with blocking safety guardrails.",
    },
    "calendar_bench_re": {
        "id": "calendar_bench_re", "name": "AA-CalendarBench RE (60)", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "requires_tools": True,
        "default_n": 60, "fast_n": 20, "aa_counterpart": "AA-CalendarBench",
        "description": "60 IANA-timezone/DST/buffer/equipment/rescheduling/date-line Calendar+Email tasks with NO UTC given in prompts & hard-fail checks.",
    },
    "code2video_re": {
        "id": "code2video_re", "name": "Code2Video RE (12)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 8, "aa_counterpart": "Code2Video-AA",
        "description": "12 interactive 1280x720 HTML5 animated explainer compositions (24K token cap) with Node syntax checks & gallery.",
    },
    "personality_bench_re": {
        "id": "personality_bench_re", "name": "PersonalityBench RE (Trait · 60)", "family": "General Reasoning",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": True, "requires_hf_token": False,
        "diagnostic_trait": True,
        "default_n": 60, "fast_n": 20, "aa_counterpart": "AA-PersonalityBench",
        "description": "60 multi-constraint diagnostic trait prompts (anti-sycophancy, conciseness, calibration, tone; 4 criteria each). Excluded from IQ averages.",
    },
}


def list_stages() -> list[dict[str, Any]]:
    return [dict(v) for v in GAMBIT_CATALOG.values()]


def get_stage_runner(stage_id: str):
    if stage_id not in GAMBIT_CATALOG:
        raise KeyError(f"Unknown Full Gambit stage: {stage_id!r}")
    from . import computer_use, docker_sandbox, open_re, upstream_public, visual_coding

    for mod in (upstream_public, visual_coding, computer_use, docker_sandbox, open_re):
        runners = getattr(mod, "RUNNERS", {})
        if stage_id in runners:
            return runners[stage_id]
    raise KeyError(f"No runner registered for {stage_id!r}")


def get_self_checks() -> dict[str, Any]:
    from . import computer_use, docker_sandbox, open_re, upstream_public, visual_coding

    checks: dict[str, Any] = {}
    for mod in (upstream_public, visual_coding, computer_use, docker_sandbox, open_re):
        checks.update(getattr(mod, "SELF_CHECKS", {}))
    return checks
