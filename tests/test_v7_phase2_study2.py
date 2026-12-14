"""Unit & mathematical-invariant tests for Phase 2 Study 2 (Plausible Values x Local-SAM)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_plausible_values_sam import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    TRUE_BETA1,
    TRUE_BETA2,
    _1factor_omega_jacobian_wrt_sblock,
    _fit_1factor_ml,
    _fit_joint_sem_ml_and_jacobian,
    _generate_superpopulation_and_sample,
    _sam_beta_from_S_and_omegas,
    _sam_jacobians_wrt_s,
    _vech_indices,
    build_factorial_scenarios,
    evaluate_all_arms_on_dataset,
    rubin_barnard_pool,
    run_full_factorial_simulation,
    run_timss2023_empirical_application,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = ROOT / "runs" / "phase2_study2_plausible_values_sam" / "frozen_protocol.json"
TIMSS_SAV = (
    ROOT
    / "data"
    / "raw"
    / "TIMSS_2023"
    / "extracted"
    / "TIMSS2023_IDB_SPSS_G8"
    / "2_Data Files"
    / "SPSS Data"
    / "bsgusam8.sav"
)


def _perturb_vech(S: np.ndarray, idx: int, eps: float) -> np.ndarray:
    P = S.shape[0]
    r, c = _vech_indices(P)
    S_out = S.copy()
    ri, ci = int(r[idx]), int(c[idx])
    S_out[ri, ci] += eps
    if ri != ci:
        S_out[ci, ri] += eps
    return S_out


def test_frozen_protocol_sha_and_scenario_grid() -> None:
    rec = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    proto = protocol_from_dict(rec["protocol"])
    assert verify_frozen(proto, rec["protocol_sha256"])
    assert proto.replications == 1900

    scenarios = build_factorial_scenarios()
    assert len(scenarios) == 25
    assert sum(1 for s in scenarios if s.is_null_baseline) == 1
    all_cell_ids = {f"{s.scenario_id}_{e}" for s in scenarios for e in ("beta1", "beta2")}
    assert len(all_cell_ids) == 50
    for f_id in FOCAL_HEADLINE_CELLS:
        assert f_id in all_cell_ids


def test_exact_two_step_local_sam_and_joint_sem_jacobians() -> None:
    """Verify analytical Jacobians match numerical finite differences wrt vech(S) to < 5e-4."""
    rng = np.random.default_rng(999)
    N, K = 1200, 4
    R = np.array([[1.0, 0.45, 0.20], [0.45, 1.0, 0.15], [0.20, 0.15, 1.0]])
    lat = rng.normal(size=(N, 3)) @ np.linalg.cholesky(R).T
    e1, e2, Z = lat[:, 0], lat[:, 1], lat[:, 2]
    Y = 0.40 * e1 + 0.05 * e2 + 0.35 * Z + rng.normal(0, 0.7, size=N)
    X1 = 0.70 * e1[:, None] + rng.normal(0, math.sqrt(1 - 0.49), size=(N, K))
    X2 = 0.70 * e2[:, None] + rng.normal(0, math.sqrt(1 - 0.49), size=(N, K))
    D = np.column_stack([X1, X2, Z, Y])
    Dc = D - D.mean(axis=0)
    S = (Dc.T @ Dc) / N

    l1, psi1, ok1, par1 = _fit_1factor_ml(S[:K, :K])
    l2, psi2, ok2, par2 = _fit_1factor_ml(S[K : 2 * K, K : 2 * K])
    assert ok1 and ok2

    # 1. Verify Step-1 d(omega)/d(vech(S_block))
    J_w1 = _1factor_omega_jacobian_wrt_sblock(S[:K, :K], par1)
    eps = 1e-5
    for idx in (0, 2, 5, 9):
        _, _, _, p_hi = _fit_1factor_ml(_perturb_vech(S[:K, :K], idx, eps))
        _, _, _, p_lo = _fit_1factor_ml(_perturb_vech(S[:K, :K], idx, -eps))
        num_col = (p_hi - p_lo) / (2.0 * eps)
        assert np.max(np.abs(J_w1[:, idx] - num_col)) < 5e-4

    # 2. Verify BOTH J_direct (fixed Step-1) and J_twostep (re-estimated Step-1) for Local-SAM
    J_w2 = _1factor_omega_jacobian_wrt_sblock(S[K : 2 * K, K : 2 * K], par2)
    _, J_dir, J_two, sam_ok = _sam_jacobians_wrt_s(S, par1, par2, K, K, 1, J_w1, J_w2)
    assert sam_ok

    q_full = S.shape[0] * (S.shape[0] + 1) // 2
    for idx in (0, 3, 12, 27, q_full - 2, q_full - 1):
        S_hi = _perturb_vech(S, idx, eps)
        S_lo = _perturb_vech(S, idx, -eps)
        # Fixed Step-1 -> matches J_dir
        b_hi_f, _ = _sam_beta_from_S_and_omegas(S_hi, par1, par2, K, K, 1)
        b_lo_f, _ = _sam_beta_from_S_and_omegas(S_lo, par1, par2, K, K, 1)
        assert np.max(np.abs(J_dir[:, idx] - (b_hi_f - b_lo_f) / (2.0 * eps))) < 1e-4

        # Re-estimated Step-1 -> matches J_two
        _, _, _, p1_hi = _fit_1factor_ml(S_hi[:K, :K])
        _, _, _, p2_hi = _fit_1factor_ml(S_hi[K : 2 * K, K : 2 * K])
        _, _, _, p1_lo = _fit_1factor_ml(S_lo[:K, :K])
        _, _, _, p2_lo = _fit_1factor_ml(S_lo[K : 2 * K, K : 2 * K])
        b_hi_t, _ = _sam_beta_from_S_and_omegas(S_hi, p1_hi, p2_hi, K, K, 1)
        b_lo_t, _ = _sam_beta_from_S_and_omegas(S_lo, p1_lo, p2_lo, K, K, 1)
        assert np.max(np.abs(J_two[:, idx] - (b_hi_t - b_lo_t) / (2.0 * eps))) < 5e-4

    # 3. Verify Joint-SEM one-step Jacobian J_beta_s (use eps_j=5e-4 >> gtol=1e-7)
    _, J_jsem, opt_par, d_ok = _fit_joint_sem_ml_and_jacobian(
        S, K, K, 1, l1_0=l1, psi1_0=psi1, l2_0=l2, psi2_0=psi2
    )
    assert d_ok
    eps_j = 5e-4
    for idx in (0, 5, 18, q_full - 3, q_full - 1):
        S_hi = _perturb_vech(S, idx, eps_j)
        S_lo = _perturb_vech(S, idx, -eps_j)
        b_hi, _, _, ok_h = _fit_joint_sem_ml_and_jacobian(S_hi, K, K, 1, init_par=opt_par)
        b_lo, _, _, ok_l = _fit_joint_sem_ml_and_jacobian(S_lo, K, K, 1, init_par=opt_par)
        assert ok_h and ok_l
        assert np.max(np.abs(J_jsem[:, idx] - (b_hi - b_lo) / (2.0 * eps_j))) < 5e-4


def test_rubin_barnard_pool_and_dgp_weights() -> None:
    q = np.array([0.40, 0.42, 0.38, 0.41, 0.39])
    u = np.full(5, 0.0016)
    qb, se, df = rubin_barnard_pool(q, u, nu_com=39.0)
    assert abs(qb - 0.40) < 1e-12
    expected_t = 0.0016 + 1.2 * float(np.var(q, ddof=1))
    assert abs(se - math.sqrt(expected_t)) < 1e-12
    assert 2.0 <= df <= 39.0

    # Check informative survey weight CV in clustered scenario
    sc = [s for s in build_factorial_scenarios() if s.scenario_id == "clus_J120_K8_clean_cong"][0]
    dat = _generate_superpopulation_and_sample(sc, np.random.default_rng(42))
    cv_w = float(np.std(dat["weights"], ddof=1) / np.mean(dat["weights"]))
    assert 0.40 <= cv_w <= 0.85
    assert dat["X1"].shape == (2400, 8)
    assert dat["Y_pvs"].shape == (2400, 5)
    assert set(np.unique(dat["X1"])).issubset({1.0, 2.0, 3.0, 4.0})


def test_bit_for_bit_reproducibility_small_reps() -> None:
    rec = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    proto = protocol_from_dict(rec["protocol"])
    c1, a1 = run_full_factorial_simulation(
        protocol=proto, protocol_sha256=rec["protocol_sha256"], replications=4, max_workers=2
    )
    c2, a2 = run_full_factorial_simulation(
        protocol=proto, protocol_sha256=rec["protocol_sha256"], replications=4, max_workers=1
    )
    assert c1.exploratory_deviation is True
    assert len(a1["all_cells"]) == 300
    assert a1["all_cells"] == a2["all_cells"]


@pytest.mark.skipif(not TIMSS_SAV.is_file(), reason="TIMSS 2023 G8 USA .sav not present")
def test_timss2023_empirical_application_smoke() -> None:
    res = run_timss2023_empirical_application(TIMSS_SAV)
    assert res["sample_flow"]["analytic_n"] == 6817
    assert res["sample_flow"]["n_schools"] == 209
    assert res["sample_flow"]["n_jkzones"] == 106
    for arm in ("Arm_A_EAP_FSR", "Arm_B_Croon_NaiveSE", "Arm_C_Local_SAM", "Arm_D_Joint_SEM", "Arm_E_Dual_PV"):
        c_est = res["arms"][arm]["math_confidence"]["estimate_sd"]
        c_se = res["arms"][arm]["math_confidence"]["se_sandwich_sd"]
        assert 0.20 < c_est < 0.70
        assert 0.005 < c_se < 0.10
    # JRR SEs must be present and positive for Arms A, B, C, D
    assert 0.005 < res["arms"]["Arm_C_Local_SAM"]["math_confidence"]["se_jrr_sd"] < 0.10
    assert res["descriptives"]["conf_wording_corr_gap"] > 0.20
