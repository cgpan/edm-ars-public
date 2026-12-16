"""Unit tests for Phase 2 Study 1 Multilevel Fair CATE simulation & ELS:2002 engine."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sim_multilevel_fair_cate import (
    DGPScenario,
    build_factorial_scenarios,
    compute_oracle_truth,
    estimate_se_from_if,
    evaluate_all_arms_on_dataset,
    fair_cate_functional_and_if,
    run_full_factorial_simulation,
    simulate_clustered_dataset,
)
from src.research.v7_bridge import SimulationContractError


def _dummy_protocol(reps: int = 100) -> SimulationProtocol:
    return SimulationProtocol(
        title="Test Multilevel Fair CATE Protocol",
        gap_type="neutral_comparison",
        aims="Test aims",
        data_generating_mechanism="Test DGP",
        estimands="i-CATE_fair and c-CATE_fair",
        methods="Arm A vs Arm B vs Arm C vs Arm D vs Oracle",
        performance_measures=(PerformanceTarget("95% CI coverage", target_mcse=0.05, assumed_value=0.95),),
        seeds=(101, 102, 103),
        software="Python test",
        gap_memo_sha256="a" * 64,
        neutral_comparison=True,
        confounding_or_bias_scenarios=("null baseline",),
    )


def test_factorial_grid_has_25_scenarios_including_null_baseline() -> None:
    scenarios = build_factorial_scenarios()
    assert len(scenarios) == 25
    nulls = [s for s in scenarios if s.is_null_baseline]
    assert len(nulls) == 1
    assert nulls[0].icc == 0.0 and not nulls[0].ics and not nulls[0].high_confounding


def test_fairness_projection_influence_function_is_zero_mean_and_matches_bootstrap() -> None:
    rng = np.random.default_rng(777)
    sc = DGPScenario("t1", "test", icc=0.25, mean_cluster_size=20, ics=True, high_confounding=False, n_clusters=60)
    data = simulate_clustered_dataset(sc, rng)
    gamma = data["tau_true"] + rng.normal(0.0, 1.0, size=data["Y"].size)
    # Add cluster-level noise so cluster SE >> i.i.d. SE
    clu_noise = rng.normal(0.0, 0.8, size=60)[data["cluster_id"]]
    gamma = gamma + clu_noise

    w_clu = 1.0 / (60.0 * data["n_j"])
    w_clu /= w_clu.sum()
    for con in ("none", "demographic_parity", "equalized_opportunity"):
        theta, infl, diag = fair_cate_functional_and_if(gamma, data["A"], data["R"], w_clu, con, delta=0.05)
        assert math.isfinite(theta)
        assert abs(float(np.sum(infl))) < 1e-10
        se_iid, _ = estimate_se_from_if(infl, data["cluster_id"], 60, "iid")
        se_clu, tc = estimate_se_from_if(infl, data["cluster_id"], 60, "cluster")
        assert se_clu > se_iid * 1.4  # strong ICC makes cluster SE much larger than naive i.i.d. SE
        assert tc > 1.99

        # Cross-check cluster sandwich SE against 400-draw cluster Rademacher multiplier bootstrap
        boot_vals = np.empty(400)
        for b in range(400):
            mult_c = rng.choice([-1.0, 1.0], size=60)
            boot_vals[b] = theta + float(np.sum(infl * mult_c[data["cluster_id"]]))
        se_boot = float(np.std(boot_vals, ddof=1))
        assert abs(se_clu - se_boot) / se_clu < 0.12


def test_ics_causes_strict_divergence_between_icate_and_ccate_truth() -> None:
    sc_no_ics = DGPScenario("noics", "noics", icc=0.15, mean_cluster_size=20, ics=False, high_confounding=False)
    sc_ics = DGPScenario("ics", "ics", icc=0.15, mean_cluster_size=20, ics=True, high_confounding=False)
    t_no = compute_oracle_truth(sc_no_ics, seed=999, n_clusters=40_000)
    t_yes = compute_oracle_truth(sc_ics, seed=999, n_clusters=40_000)

    # Without ICS, i-CATE and c-CATE agree closely
    assert abs(t_no[("demographic_parity", "iCATE")] - t_no[("demographic_parity", "cCATE")]) < 0.015
    # With moderate ICS, larger schools have higher tau -> i-CATE > c-CATE materially!
    gap = t_yes[("demographic_parity", "iCATE")] - t_yes[("demographic_parity", "cCATE")]
    assert gap > 0.10


def test_arm_behavior_undercoverage_with_icc_and_fe_recovery_under_high_confounding() -> None:
    # Small 60-rep test proving key directional statistical mechanics cleanly
    sc_high = DGPScenario("hc", "high conf", icc=0.30, mean_cluster_size=25, ics=False, high_confounding=True, n_clusters=60)
    truth = compute_oracle_truth(sc_high, seed=555, n_clusters=40_000)
    true_dp = truth[("demographic_parity", "iCATE")]

    rng = np.random.default_rng(12345)
    est_a, se_a, tc_a = [], [], []
    est_c, se_c, tc_c = [], [], []
    est_d, se_d, tc_d = [], [], []
    est_o, se_o, tc_o = [], [], []
    for _ in range(50):
        data = simulate_clustered_dataset(sc_high, rng)
        res = evaluate_all_arms_on_dataset(data, 60, rng, include_oracle=True)
        for arm, eb, sb, tb in (
            ("Arm_A_IID", est_a, se_a, tc_a),
            ("Arm_C_ClusterWeighted", est_c, se_c, tc_c),
            ("Arm_D_WithinClusterFE", est_d, se_d, tc_d),
            ("Arm_O_Oracle", est_o, se_o, tc_o),
        ):
            th, s, tc = res[(arm, "demographic_parity", "iCATE")]
            eb.append(th)
            sb.append(s)
            tb.append(tc)

    bias_c = abs(float(np.mean(est_c)) - true_dp)
    bias_d = abs(float(np.mean(est_d)) - true_dp)
    bias_o = abs(float(np.mean(est_o)) - true_dp)
    # Under strong unmeasured cluster confounding (gamma_U=0.85, beta_U=0.95), Arm D beats Arm C on |bias|!
    assert bias_o < 0.08
    assert bias_c > 0.12
    assert bias_d < bias_c * 0.65


def test_tampered_protocol_sha256_fails_closed_and_parallel_is_reproducible() -> None:
    proto = _dummy_protocol()
    sc = DGPScenario("mini", "mini", icc=0.15, mean_cluster_size=12, ics=False, high_confounding=False, n_clusters=30)

    with pytest.raises(SimulationContractError, match="does not match frozen protocol digest"):
        run_full_factorial_simulation(
            protocol=proto,
            protocol_sha256="0" * 64,
            replications=4,
            max_workers=1,
            oracle_mc_clusters=5000,
            scenarios_override=[sc],
        )

    c1, a1 = run_full_factorial_simulation(
        protocol=proto,
        protocol_sha256=proto.digest(),
        replications=5,
        max_workers=1,
        oracle_mc_clusters=5000,
        scenarios_override=[sc],
    )
    c2, a2 = run_full_factorial_simulation(
        protocol=proto,
        protocol_sha256=proto.digest(),
        replications=5,
        max_workers=2,
        oracle_mc_clusters=5000,
        scenarios_override=[sc],
    )
    assert c1.protocol_sha256 == proto.digest()
    assert a1["all_cells"] == a2["all_cells"]
