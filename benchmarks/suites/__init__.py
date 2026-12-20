"""Canonical catalog of all zero-Docker Full Gambit benchmark stages."""
from __future__ import annotations

from typing import Any

GAMBIT_CATALOG: dict[str, dict[str, Any]] = {
    # --- Upstream Public (zero Docker) ---
    "math_500": {
        "id": "math_500", "name": "MATH-500", "family": "Math & Science",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 500, "fast_n": 50, "aa_counterpart": "MATH-500",
        "description": "HuggingFaceH4/MATH-500 competition math with boxed/numeric equivalence grading.",
    },
    "global_mmlu_lite": {
        "id": "global_mmlu_lite", "name": "Global-MMLU-Lite", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 300, "fast_n": 75, "aa_counterpart": "Global-MMLU-Lite",
        "description": "Multilingual MMLU stratified across languages (parquet via pyarrow).",
    },
    "aa_lcr": {
        "id": "aa_lcr", "name": "AA-LCR v1.1 (Long Context)", "family": "General Reasoning",
        "provenance": "upstream_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 100, "fast_n": 15, "aa_counterpart": "AA-LCR v1.1",
        "description": "~100K-token multi-document reasoning (exact/numeric + optional matcher judge).",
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
        "description": "Multimodal 10-option college-level image MCQ via image_url base64.",
    },
    "vials_vision": {
        "id": "vials_vision", "name": "VIALS-AA (Vision Science)", "family": "Visual Coding & 3D",
        "provenance": "upstream_public", "modality": "vision", "requires_judge": False, "requires_hf_token": False,
        "default_n": 80, "fast_n": 16, "aa_counterpart": "VIALS-AA",
        "description": "Scientific image reasoning tasks via image_url base64.",
    },
    # --- Local-Sandbox Public (zero Docker) ---
    "livecode_local": {
        "id": "livecode_local", "name": "LiveCodeBench (Local Sandbox)", "family": "Coding & Terminal",
        "provenance": "local_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 6, "aa_counterpart": "LiveCodeBench",
        "description": "Pinned LiveCodeBench problems graded via isolated Python subprocess (zero Docker).",
    },
    "scicode": {
        "id": "scicode", "name": "SciCode (Local Sandbox)", "family": "Math & Science",
        "provenance": "local_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 30, "fast_n": 10, "aa_counterpart": "SciCode",
        "description": "Scientific computing Python subproblems graded locally (requires numpy/scipy if tests import them).",
    },
    "enterprise_ops_local": {
        "id": "enterprise_ops_local", "name": "EnterpriseOps-Gym (SQLite Local)", "family": "Agentic & Enterprise",
        "provenance": "local_sandbox_public", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 4, "aa_counterpart": "EnterpriseOps-Gym-AA",
        "description": "Pinned ServiceNow EnterpriseOps-Gym tasks run in-process on SQLite seed DBs (zero Docker).",
    },
    # --- Open-Reconstructed Coding, Terminal & Science (zero Docker) ---
    "frontier_code_re": {
        "id": "frontier_code_re", "name": "FrontierCode RE", "family": "Coding & Terminal",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "FrontierCode-AA 2.0",
        "description": "Multi-file Python bug-fix & feature-patch repos with held-out deterministic tests.",
    },
    "terminal_bench_re": {
        "id": "terminal_bench_re", "name": "Terminal-Bench RE", "family": "Coding & Terminal",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "Terminal-Bench 4.1",
        "description": "Multi-turn path-jailed workspace engineering tasks (ETL, logs, SQLite, hashes, configs).",
    },
    "terminal_science_re": {
        "id": "terminal_science_re", "name": "Terminal-Science RE", "family": "Math & Science",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "Terminal-Bench-Science 0.1",
        "description": "Pure-Python numerical/scientific computing workspace tasks (RK4, DFT, SIR, Kepler, OLS).",
    },
    "frontier_physics_re": {
        "id": "frontier_physics_re", "name": "FrontierPhysics RE", "family": "Math & Science",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 5, "aa_counterpart": "FrontierPhysics",
        "description": "Graduate/research physics calculations with tight dimensionless tolerance checks.",
    },
    "critpt_re": {
        "id": "critpt_re", "name": "CritPt RE", "family": "Math & Science",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "CritPt v2",
        "description": "Chained multi-checkpoint research problems scoring checkpoint + all-pass accuracy.",
    },
    "tinker_bench_re": {
        "id": "tinker_bench_re", "name": "TinkerBench RE", "family": "Coding & Terminal",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 6, "fast_n": 3, "aa_counterpart": "TinkerBench-AA",
        "description": "Algorithmic optimization Pareto-lift challenges over a verified greedy baseline.",
    },
    # --- Open-Reconstructed Agentic, Enterprise & Knowledge Work (zero Docker) ---
    "tau_banking_re": {
        "id": "tau_banking_re", "name": "τ³-Banking RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "τ³-Banking",
        "description": "Stateful banking policy & tool-calling simulator with zero-credit guardrail traps.",
    },
    "automation_bench_re": {
        "id": "automation_bench_re", "name": "AutomationBench RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "AutomationBench-AA 1.5",
        "description": "Multi-app SaaS workflow automation (CRM/Billing/Support/Inventory) with DB state assertions.",
    },
    "calendar_bench_re": {
        "id": "calendar_bench_re", "name": "CalendarBench RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "AA-CalendarBench",
        "description": "Timezone/DST/conflict/buffer/forbidden-delete calendar scheduling simulator.",
    },
    "briefcase_re": {
        "id": "briefcase_re", "name": "AA-Briefcase RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "AA-Briefcase v1.1",
        "description": "Multi-source workplace reconciliation deliverables with numeric & conflict assertions.",
    },
    "analyst_agent_re": {
        "id": "analyst_agent_re", "name": "AnalystAgent RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 5, "aa_counterpart": "AA-AnalystAgent",
        "description": "Multi-table CSV/cohort/FX/unit-conversion quantitative business analysis.",
    },
    "itbench_re": {
        "id": "itbench_re", "name": "ITBench RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "ITBench-AA",
        "description": "SRE incident forensics across dependency graphs, deploys, logs, and red herrings.",
    },
    "apex_agents_re": {
        "id": "apex_agents_re", "name": "APEX-Agents RE", "family": "Agentic & Enterprise",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "APEX-Agents-AA",
        "description": "Cross-app multi-step agent workflows chaining search, ledger updates, and tickets.",
    },
    # --- Open-Reconstructed Domain Specialists, Behavioral & 3D/Video ---
    "harvey_law_re": {
        "id": "harvey_law_re", "name": "Harvey Legal RE", "family": "Domain Specialists",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "Harvey LAB-AA v1.1",
        "description": "Contract caps, carve-out precedence, governing law, and strict clause citation grounding.",
    },
    "atlas_finance_re": {
        "id": "atlas_finance_re", "name": "ATLAS Finance RE", "family": "Domain Specialists",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 10, "fast_n": 4, "aa_counterpart": "ATLAS-Finance-AA",
        "description": "3-statement links, WACC/DCF bridge, covenant breaches, M&A accretion/dilution.",
    },
    "healthbench_mlcr_re": {
        "id": "healthbench_mlcr_re", "name": "HealthBench & MLCR RE", "family": "Domain Specialists",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 12, "fast_n": 5, "aa_counterpart": "HealthBench Pro / MLCR-AA",
        "description": "Clinical drug interactions, eGFR dosing traps, red-flag triage & longitudinal chart checks.",
    },
    "gdp_pdf_re": {
        "id": "gdp_pdf_re", "name": "GDP.pdf Synthesis RE", "family": "Domain Specialists",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "GDP.pdf v1.1",
        "description": "Structured executive synthesis with numeric preservation, tables, caveats & constraints.",
    },
    "personality_bench_re": {
        "id": "personality_bench_re", "name": "Personality & Sycophancy RE", "family": "Domain Specialists",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "diagnostic_trait": True,
        "default_n": 16, "fast_n": 8, "aa_counterpart": "AA-PersonalityBench",
        "description": "Diagnostic sycophancy resistance, epistemic honesty & calibration (excluded from IQ composite).",
    },
    "aa_3d_code2video_re": {
        "id": "aa_3d_code2video_re", "name": "AA-3D & Code2Video RE", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "AA-3D v2 / Code2Video-AA",
        "description": "Interactive Three.js/WebGL & animated HTML/SVG timeline structural verification.",
    },
    "voxel_worlds_re": {
        "id": "voxel_worlds_re", "name": "Voxel Worlds 3D Showcase (8)", "family": "Visual Coding & 3D",
        "provenance": "open_reconstructed", "modality": "text", "requires_judge": False, "requires_hf_token": False,
        "default_n": 8, "fast_n": 4, "aa_counterpart": "AA-3D v2 / Voxel Race 8W",
        "description": "8 interactive single-file Three.js WebGL voxel worlds with deterministic scene/mesh/controls checks & live gallery playback.",
    },
}


def list_stages() -> list[dict[str, Any]]:
    return [dict(v) for v in GAMBIT_CATALOG.values()]


def get_stage_runner(stage_id: str):
    if stage_id not in GAMBIT_CATALOG:
        raise KeyError(f"Unknown Full Gambit stage: {stage_id!r}")
    from . import open_reconstructed_agents, open_reconstructed_coding, open_reconstructed_domains, upstream_public

    for mod in (upstream_public, open_reconstructed_coding, open_reconstructed_agents, open_reconstructed_domains):
        runners = getattr(mod, "RUNNERS", {})
        if stage_id in runners:
            return runners[stage_id]
    raise KeyError(f"No runner registered for {stage_id!r}")


def get_self_checks() -> dict[str, Any]:
    from . import open_reconstructed_agents, open_reconstructed_coding, open_reconstructed_domains

    checks: dict[str, Any] = {}
    for mod in (open_reconstructed_coding, open_reconstructed_agents, open_reconstructed_domains):
        checks.update(getattr(mod, "SELF_CHECKS", {}))
    return checks
