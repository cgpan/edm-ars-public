"""Unit & mathematical-invariant tests for Phase 2 Study 3 (Hierarchical Group-Conditional Conformal)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_hierarchical_conformal import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    NOMINAL_COV,
    build_factorial_scenarios,
    calibrate_all_conformal_arms,
    run_els2002_conformal_application,
    run_full_factorial_simulation,
    weighted_conformal_quantile,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = ROOT / "runs" / "phase2_study3_hierarchical_conformal" / "frozen_protocol.json"
ELS_CSV = ROOT / "data" / "raw" / "els_2002" / "els_02_12_byf3pststu_v1_0.csv"


def test_frozen_protocol_sha_and_grid() -> None:
    rec = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    proto = protocol_from_dict(rec["protocol"])
    assert verify_frozen(proto, rec["protocol_sha256"])
    assert proto.replications == 3600

    scenarios = build_factorial_scenarios()
    assert len(scenarios) == 25
    assert sum(1 for s in scenarios if s.is_null_baseline) == 1
    all_ids = {f"{s.scenario_id}_{e}" for s in scenarios for e in ("marg_cov", "subgrp_A0_cov")}
    assert len(all_ids) == 50
    for f_id in FOCAL_HEADLINE_CELLS:
        assert f_id in all_ids


def test_weighted_conformal_quantile_exactness() -> None:
    # Uniform student weights 1/(N+1): for N=19, alpha=0.10 -> ceil(0.90*20) = 18th order stat
    scores = np.arange(1.0, 20.0)
    w = np.full(19, 1.0 / 20.0)
    q, fb = weighted_conformal_quantile(scores, w, alpha=0.10)
    assert not fb
    assert q == 18.0

    # Small sample N=8, alpha=0.10 -> total weight 8/9 = 0.8889 < 0.90 -> +inf fallback
    q_inf, fb_inf = weighted_conformal_quantile(np.arange(1.0, 9.0), np.full(8, 1.0 / 9.0), alpha=0.10)
    assert fb_inf
    assert np.isinf(q_inf)

    # Cluster-weighted vs student-weighted divergence under ICS:
    # 1 huge low-score cluster (n=90, score=1.0) + 9 tiny high-score clusters (n=1 each, score=10.0)
    sc = np.concatenate([np.ones(90), np.full(9, 10.0)])
    sch = np.concatenate([np.zeros(90, dtype=int), np.arange(1, 10, dtype=int)])
    A = np.zeros(99, dtype=int)
    res = calibrate_all_conformal_arms(sc, A, sch, np.random.default_rng(42))
    # Student-level SCP sees 90/100 = 0.90 mass at score 1.0 -> q_SCP = 1.0!
    assert res["Arm_A_SCP"]["q0"] == 1.0
    # Cluster-weighted HCP-CW sees 1/11 mass at 1.0 and 9/11 at 10.0 -> q_HCP_CW = 10.0!
    assert res["Arm_D_HCP_CW"]["q0"] == 10.0
    assert res["Arm_C_HCP_Sub"]["q0"] == 10.0


def test_bit_for_bit_reproducibility_small_reps() -> None:
    rec = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    proto = protocol_from_dict(rec["protocol"])
    c1, a1 = run_full_factorial_simulation(
        protocol=proto, protocol_sha256=rec["protocol_sha256"], replications=8, max_workers=2
    )
    c2, a2 = run_full_factorial_simulation(
        protocol=proto, protocol_sha256=rec["protocol_sha256"], replications=8, max_workers=1
    )
    assert c1.exploratory_deviation is True
    assert c1.nominal_coverage == NOMINAL_COV
    assert len(a1["all_cells"]) == 300
    assert a1["all_cells"] == a2["all_cells"]


@pytest.mark.skipif(not ELS_CSV.is_file(), reason="ELS:2002 CSV not present")
def test_els2002_conformal_smoke() -> None:
    res = run_els2002_conformal_application(ELS_CSV, n_splits=5)
    assert res["sample_flow"]["analytic_n"] == 11610
    assert res["sample_flow"]["n_schools"] == 733
    assert 0.15 < res["descriptives"]["icc_math12"] < 0.35
    assert 0.15 < res["descriptives"]["icc_low_ses"] < 0.30
    assert res["descriptives"]["icc_urm"] > 0.25
    for arm in [a for a in ARMS if a != "Arm_O_Oracle"]:
        cov = res["by_protected_attribute"]["ses_low_priority"]["unseen_J220"][arm]["marg_cov_cw"]
        w = res["by_protected_attribute"]["ses_low_priority"]["unseen_J220"][arm]["mean_width_pts"]
        assert 0.80 < cov < 0.98
        assert 10.0 < w < 25.0
