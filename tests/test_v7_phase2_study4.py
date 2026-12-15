"""Unit tests for Phase 2 Study 4 (Fairness Auditing Under Informative Longitudinal Attrition)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_fairness_attrition import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    ScenarioSpec,
    _run_one_scenario,
    build_all_scenarios,
    get_frozen_ews_context,
    run_hsls09_fairness_application,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = ROOT / "runs" / "phase2_study4_fairness_attrition" / "frozen_protocol.json"
RT_PATH = ROOT / "runs" / "phase2_study4_fairness_attrition" / "ademp_red_team_report.json"
HSLS_CSV = ROOT / "data" / "raw" / "hsls_17_student_pets_sr_v1_0.csv"


def test_study4_frozen_protocol_integrity() -> None:
    assert FROZEN_PATH.is_file(), "Missing Study 4 frozen_protocol.json"
    rec = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    proto = protocol_from_dict(rec["protocol"])
    assert verify_frozen(proto, rec["protocol_sha256"])
    assert proto.replications == 1900
    assert len(build_all_scenarios()) == 25
    assert len(FOCAL_HEADLINE_CELLS) == 10
    rt = json.loads(RT_PATH.read_text(encoding="utf-8"))
    assert rt["verdict"] == "PASS"


def test_study4_double_robustness_se_calibration_and_mnar_breakdown() -> None:
    ctx = get_frozen_ews_context()
    # Non-zero baseline fairness gaps
    assert abs(ctx.true_delta_tpr) > 0.05
    assert abs(ctx.true_delta_fpr) > 0.03

    # 1. Well-specified MAR 35% near-positivity (n=5000, R=120 quick check)
    sc_ok = ScenarioSpec("mar35_np_n5000_both_correct", "ok", 5000, "mar35_np", "both_correct")
    rows_ok = {
        (r["estimand"], r["method"]): r
        for r in _run_one_scenario(sc_ok, replications=120, base_seed=4201)
    }
    # Complete-case must be visibly biased under strong MAR
    assert abs(rows_ok[("delta_TPR", "Arm_A_CC")]["bias"]) > 0.02
    # Arms B, C, D, E should have small bias and well-calibrated SEs (0.80 <= ModSE/EmpSE <= 1.25)
    for arm in ("Arm_B_IPCW", "Arm_C_MI", "Arm_D_DR_Param", "Arm_E_DR_Flex", "Arm_O_Oracle"):
        r = rows_ok[("delta_TPR", arm)]
        assert abs(r["bias"]) < 0.015, f"{arm} biased under both_correct: {r['bias']}"
        assert 0.80 <= r["se_ratio_mod_emp"] <= 1.25, f"{arm} SE miscalibrated: {r['se_ratio_mod_emp']}"
        assert r["coverage"] >= 0.88, f"{arm} undercovered: {r['coverage']}"

    # 2. Both misspecified under MAR 35%: parametric arms fail, ONLY Arm E DR_Flex recovers
    sc_bm = ScenarioSpec("mar35_np_n5000_both_misspec", "bm", 5000, "mar35_np", "both_misspec")
    rows_bm = {
        (r["estimand"], r["method"]): r
        for r in _run_one_scenario(sc_bm, replications=80, base_seed=4202)
    }
    assert abs(rows_bm[("delta_TPR", "Arm_E_DR_Flex")]["bias"]) < 0.015
    assert rows_bm[("delta_TPR", "Arm_E_DR_Flex")]["coverage"] >= 0.88

    # 3. MNAR 35%: ALL MAR arms (including Arm D and Arm E) break down
    sc_mnar = ScenarioSpec("mnar35_n5000_both_correct", "mnar", 5000, "mnar35", "both_correct")
    rows_mnar = {
        (r["estimand"], r["method"]): r
        for r in _run_one_scenario(sc_mnar, replications=80, base_seed=4203)
    }
    assert rows_mnar[("delta_TPR", "Arm_D_DR_Param")]["coverage"] < 0.85
    assert rows_mnar[("delta_TPR", "Arm_E_DR_Flex")]["coverage"] < 0.85


def test_study4_bit_for_bit_reproducibility() -> None:
    sc = ScenarioSpec("null_mcar_n2500_r25", "null", 1000, "mcar25", "both_correct", is_null=True)
    r1 = _run_one_scenario(sc, replications=15, base_seed=9991)
    r2 = _run_one_scenario(sc, replications=15, base_seed=9991)
    assert r1 == r2
    assert len(r1) == 2 * len(ARMS)


@pytest.mark.skipif(not HSLS_CSV.is_file(), reason="HSLS:09 public-use CSV not present")
def test_study4_hsls09_empirical_smoke() -> None:
    res = run_hsls09_fairness_application(HSLS_CSV)
    assert res["sample_flow"]["raw_n"] == 23503
    assert res["sample_flow"]["baseline_analytic_n"] == 21444
    assert res["sample_flow"]["retained_n"] == 15909
    assert 25.0 <= res["descriptives"]["attrition_overall_pct"] <= 26.5
    for attr in ("ses_low_priority", "urm_priority"):
        arms = res["by_protected_attribute"][attr]["arms"]
        for k in ("Arm_A_CC", "Arm_B_IPCW", "Arm_C_MI", "Arm_D_DR_Param", "Arm_E_DR_Flex", "NCES_W4W1STU_BRR"):
            assert k in arms
            assert arms[k]["se_TPR"] > 0
            assert arms[k]["se_FPR"] > 0
        curve = res["by_protected_attribute"][attr]["mnar_sensitivity"]["curve"]
        assert len(curve) == 7
        assert curve[0]["gamma"] == 1.0
        # Bounds widen monotonically as Gamma increases
        w0 = curve[0]["delta_TPR_bound_hi"] - curve[0]["delta_TPR_bound_lo"]
        w_last = curve[-1]["delta_TPR_bound_hi"] - curve[-1]["delta_TPR_bound_lo"]
        assert w_last > w0
