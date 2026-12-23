"""Offline tests for benchmarks/frontier_scorecard.py and openllms-card/v3.1 validation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.frontier_scorecard import aggregate_artifacts, compute_aa_omniscience_index
from cards.render_retina_card import render_html, validate_card_data


def _sample_iq_v2(complete: bool = True) -> dict:
    return {
        "schema": "openllms-iq-standard/2.0",
        "tier": 2,
        "model": "test-model",
        "pack": "Q8_0",
        "machine_id": "spark-1",
        "serving_config": {"provider": "local", "auth_mode": "none", "transport": "http-v1"},
        "summary": {
            "suite_status": "complete" if complete else "incomplete",
            "composite_index": 72.5 if complete else None,
            "dsml_leaks": 0,
            "sample_errors": 0,
            "humaneval_rush_tps": 140.2,
            "overall_comp_tps": 85.4,
        },
        "pillars": {
            "bbeh_extra_hard": {"pillar": "Extra-Hard Reasoning", "score_pct": 50.0, "n": 230},
            "livebench": {"pillar": "LiveBench", "score_pct": 60.0, "n": 150},
            "musr_deductive": {"pillar": "Multi-Step Deduction", "score_pct": 70.0, "n": 150},
            "gpqa_diamond": {"pillar": "Graduate STEM", "score_pct": 75.0, "n": 198},
            "mmlu_pro": {"pillar": "Broad Knowledge", "score_pct": 80.0, "n": 200},
            "bfcl_v3": {"pillar": "Tool Calling", "score_pct": 90.0, "n": 256},
        },
        "benchmarks": [{"id": "bfcl_v3", "dsml_leaks": 0}],
    }


def _sample_holdout(pack: str, statuses: list[str], *, panel: str = "holdout") -> dict:
    ids = [f"q{i}" for i in range(len(statuses))]
    areas = ["finqa" if i % 2 == 0 else "bbeh" for i in range(len(statuses))]
    rows = [{"id": ids[i], "status": statuses[i], "seconds": 1.0, "output": 20} for i in range(len(statuses))]
    solved = sum(1 for s in statuses if s == "pass")
    outcomes: dict[str, int] = {}
    for s in statuses:
        outcomes[s] = outcomes.get(s, 0) + 1
    return {
        "schema": "openllms-mac/5",
        "panel": panel,
        "model": "test-model",
        "pack": pack,
        "ids": ids,
        "areas": areas,
        "rows": rows,
        "wall_s": 10.0,
        "summary": {"state": "scored", "attempts": len(statuses), "solved": solved, "pass_pct": round(100.0 * solved / len(statuses), 2), "outcomes": outcomes},
    }


class TestFrontierScorecard(unittest.TestCase):
    def test_aa_omniscience_formula(self) -> None:
        # 10*acc + 5*(1-halluc) / 15 * 100
        self.assertEqual(compute_aa_omniscience_index(60.0, 90.0), 70.0)
        self.assertEqual(compute_aa_omniscience_index(100.0, 100.0), 100.0)
        self.assertEqual(compute_aa_omniscience_index(0.0, 0.0), 0.0)

    def test_strict_gating_without_and_with_omniscience_judge(self) -> None:
        ifb = {
            "schema": "openllms-mac/5",
            "panel": "ifbench-all",
            "summary": {"state": "scored", "attempts": 300, "pass_pct": 80.0, "strict_pct": 72.0},
        }
        holdout = _sample_holdout("Q8_0", ["pass", "wrong"] * 128)  # 256 items, 50%
        omni_unjudged = {"schema": "openllms-mac/5", "panel": "omniscience-all", "summary": {"state": "review", "attempts": 300}}

        sc_no_judge = aggregate_artifacts(
            iq_doc=_sample_iq_v2(True),
            ifbench_doc=ifb,
            holdout_doc=holdout,
            omniscience_doc=omni_unjudged,
        )
        # 5 deterministic: (50 + 60 + 70 + 80 + 50) / 5 = 62.0
        self.assertEqual(sc_no_judge["summary"]["headroom_v3_deterministic_composite"], 62.0)
        self.assertIsNone(sc_no_judge["summary"]["headroom_v3_composite"])
        self.assertEqual(sc_no_judge["summary"]["continuity_v2_composite"], 72.5)
        self.assertEqual(sc_no_judge["pillars"]["ifbench_all"]["strict_pct"], 72.0)

        # Partial n=32 or screen panel MUST NOT unlock headroom_v3_*
        sc_partial = aggregate_artifacts(
            iq_doc=_sample_iq_v2(True),
            ifbench_doc=ifb,
            holdout_doc=_sample_holdout("Q8_0", ["pass", "wrong"] * 16),
        )
        self.assertIsNone(sc_partial["summary"]["headroom_v3_deterministic_composite"])
        sc_screen = aggregate_artifacts(
            iq_doc=_sample_iq_v2(True),
            ifbench_doc=ifb,
            holdout_doc=_sample_holdout("Q8_0", ["pass", "wrong"] * 128, panel="screen"),
        )
        self.assertIsNone(sc_screen["summary"]["headroom_v3_deterministic_composite"])

        omni_judged = {
            "schema": "openllms-mac/5",
            "panel": "omniscience-all",
            "judge": {"model": "fixed-judge"},
            "summary": {"state": "scored", "attempts": 300, "pass_pct": 60.0, "hallucination_pct": 10.0, "non_hallucination_pct": 90.0, "net_pct": 50.0},
        }
        # 256 items: 192 pass, 64 wrong (75%); vs holdout (128 pass, 128 wrong -> 64 losses, 0 gains)
        ref_statuses = (["pass", "pass", "pass", "wrong"] * 64)
        ref_holdout = _sample_holdout("BF16", ref_statuses)
        sc_full = aggregate_artifacts(
            iq_doc=_sample_iq_v2(True),
            ifbench_doc=ifb,
            holdout_doc=holdout,
            reference_holdout_doc=ref_holdout,
            omniscience_doc=omni_judged,
        )
        # 6 full: (50 + 60 + 70 + 80 + 50 + 70) / 6 = 63.33
        self.assertEqual(sc_full["summary"]["headroom_v3_composite"], 63.33)
        self.assertEqual(sc_full["pillars"]["omniscience_all"]["score_pct"], 70.0)
        self.assertIsNotNone(sc_full["paired_holdout_diff"])
        self.assertEqual(sc_full["paired_holdout_diff"]["overall"]["losses"], 64)
        self.assertEqual(sc_full["paired_holdout_diff"]["overall"]["gains"], 0)
        self.assertEqual(sc_full["paired_holdout_diff"]["overall"]["conditional_loss_pct"], 33.33)

    def test_merge_multiple_iq_docs_prefers_larger_n(self) -> None:
        doc_small = {
            "schema": "openllms-iq-standard/2.0",
            "pillars": {
                "bbeh_extra_hard": {"pillar": "Extra-Hard Reasoning", "score_pct": 40.0, "n": 115},
                "gpqa_diamond": {"pillar": "Graduate STEM", "score_pct": 70.0, "n": 198},
            },
            "summary": {"dsml_leaks": 0, "sample_errors": 0},
        }
        doc_large = {
            "schema": "openllms-iq-standard/2.0",
            "pillars": {
                "bbeh_extra_hard": {"pillar": "Extra-Hard Reasoning", "score_pct": 52.0, "n": 230},
            },
            "summary": {"dsml_leaks": 0, "sample_errors": 0},
        }
        sc = aggregate_artifacts(iq_docs=[doc_small, doc_large])
        self.assertEqual(sc["pillars"]["bbeh_extra_hard"]["score_pct"], 52.0)
        self.assertEqual(sc["pillars"]["bbeh_extra_hard"]["n"], 230)
        self.assertEqual(sc["pillars"]["gpqa_diamond"]["score_pct"], 70.0)

    def test_incomplete_iq_withholds_composites(self) -> None:
        sc = aggregate_artifacts(iq_doc=_sample_iq_v2(False))
        self.assertIsNone(sc["summary"]["continuity_v2_composite"])
        self.assertIsNone(sc["summary"]["headroom_v3_deterministic_composite"])
        self.assertIsNone(sc["summary"]["headroom_v3_composite"])

    def test_retina_card_v3_1_validation(self) -> None:
        from dashboard.exporter import export_retina_card_json

        run_rec = {
            "id": "r1",
            "model": "test-model",
            "pack": "Q8_0",
            "rig_id": "spark-1",
            "wave": "w24",
            "provider": "local",
            "auth_mode": "none",
            "transport": "http-v1",
            "status": "done",
            "is_frontier_baseline": False,
            "summary": {
                "scorecard_summary": {"headroom_v3_composite": 63.33, "headroom_v3_deterministic_composite": 62.0, "continuity_v2_composite": 72.5, "dsml_leaks": 0, "sample_errors": 0},
                "pillars": {
                    "ifbench_all": {"score_pct": 80.0},
                    "omniscience_all": {"score_pct": 70.0},
                    "quant_holdout": {"score_pct": 50.0},
                    "bbeh_extra_hard": {"score_pct": 50.0},
                    "livebench": {"score_pct": 60.0},
                    "musr_deductive": {"score_pct": 70.0},
                    "gpqa_diamond": {"score_pct": 75.0},
                    "mmlu_pro": {"score_pct": 80.0},
                    "bfcl_v3": {"score_pct": 90.0},
                },
                "speed": {"c1_off_tps": {"JSON": 100.0}, "c1_off_median_tps": 100.0, "max_slo_concurrency": 64, "max_slo_agg_tok_s": 1200.0, "peak_agg_tok_s": 1500.0, "cliff_concurrency": 96},
            },
        }
        res = export_retina_card_json(run_rec)
        self.assertEqual(res["card"]["schema"], "openllms-card/v3.1")
        self.assertEqual(res["validation_errors"], [])
        self.assertEqual(res["opsec_hit_count"], 0)
        self.assertEqual(validate_card_data(res["card"]), [])
        html = render_html(res["card"])
        self.assertIn("FRONTIER IQ v3", html)
        self.assertNotIn(">None<", html)
        self.assertNotIn(" None ", html)


if __name__ == "__main__":
    unittest.main()
