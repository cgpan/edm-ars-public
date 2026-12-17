"""Milestone M3 tests: Crossed Factorial Grids, Hard Realization/Non-Degeneracy Oracles & MI Sensitivities (`L4`, `L5`, `L7`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmars.estimators.registry import CertifiedEstimatorRegistry
from src.empirical_causal_designs import (
    execute_declared_empirical_sensitivities,
    run_mi_rubin_causal_sensitivity,
)
from src.findings_memory import admit_methodological_finding
from src.research.protocol import (
    PerformanceTarget,
    SimulationProtocol,
    expand_crossed_factorial_grid,
    resolve_display_label,
)
from src.research.sanity_oracle import (
    evaluate_sanity_on_results,
    evaluate_v10_execution_oracles,
    verify_table_figure_value_consistency,
)


def test_expand_crossed_factorial_grid_and_display_labels() -> None:
    cells, targets, dgp_lbls = expand_crossed_factorial_grid(
        {
            "clusters": [20, 60, 120],
            "icc": [0.05, 0.25, 0.45],
            "missing_rate": [0.0, 0.30],
        },
        include_null_baseline=True,
    )
    # 3 x 3 x 2 = 18 crossed cells (including null_baseline replacing the first combo)
    assert len(cells) == 18
    assert cells[0] == "null_baseline"
    assert targets["null_baseline"] == {"clusters": 20, "icc": 0.05, "missing_rate": 0.0}
    for cid in cells:
        assert len(dgp_lbls[cid]["short"]) <= 22
        assert len(dgp_lbls[cid]["full"]) >= 5

    arm_map = {"arm_c_croon_sam": {"short": "Croon-SAM", "full": "Croon Bias-Corrected SAM"}}
    assert resolve_display_label("arm_c_croon_sam", arm_map, mode="short") == "Croon-SAM"
    assert resolve_display_label("arm_c_croon_sam", arm_map, mode="full") == "Croon Bias-Corrected SAM"


def test_dgp_target_realization_and_collapsed_crossover_oracles() -> None:
    bad_results = {
        "gap_type": "assumption_relaxation",
        "replications_executed": 1900,
        "target_replications": 1900,
        "cell_targets": {
            "null_baseline": {"cluster_size_cv": 0.0, "violation_severity": 0.0},
            "stress_1": {"cluster_size_cv": 0.85, "violation_severity": 0.20},
            "stress_2": {"cluster_size_cv": 0.85, "violation_severity": 0.20},
        },
        "cell_diagnostics": {
            "null_baseline": {"realized_cluster_size_cv": 0.02, "violation_severity": 0.0},
            "stress_1": {"realized_cluster_size_cv": 0.04, "violation_severity": 0.20},  # Failed to realize CV=0.85!
            "stress_2": {"realized_cluster_size_cv": 0.83, "violation_severity": 0.20},  # Only 2 distinct severities {0.0, 0.20}!
        },
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols": {"bias": 0.001, "rmse": 0.050, "empirical_se": 0.050, "model_se_mean": 0.050, "coverage": 0.95},
                "arm_b_robust": {"bias": 0.002, "rmse": 0.053, "empirical_se": 0.053, "model_se_mean": 0.052, "coverage": 0.95},
            },
            "stress_1": {
                "arm_a_ols": {"bias": 0.080, "rmse": 0.095, "empirical_se": 0.052, "model_se_mean": 0.050, "coverage": 0.72},
                "arm_b_robust": {"bias": 0.005, "rmse": 0.056, "empirical_se": 0.056, "model_se_mean": 0.055, "coverage": 0.94},
            },
            "stress_2": {
                "arm_a_ols": {"bias": 0.090, "rmse": 0.104, "empirical_se": 0.052, "model_se_mean": 0.050, "coverage": 0.68},
                "arm_b_robust": {"bias": 0.006, "rmse": 0.057, "empirical_se": 0.057, "model_se_mean": 0.056, "coverage": 0.94},
            },
        },
    }
    viols = evaluate_v10_execution_oracles(bad_results)
    codes = {v.code for v in viols}
    assert "DGP_TARGET_NOT_REALIZED" in codes
    assert "COLLAPSED_CROSSOVER_GRID" in codes


def test_pairwise_degeneracy_croon_bug_and_variance_comparator_distinction() -> None:
    # 1. Broken Croon formula (|bias_croon| > |bias_naive| everywhere) + B3 MICE==CC clone + B1 TIMSS empirical clone
    defective_res = {
        "replications_executed": 100,
        "simulation_cells": {
            "null_baseline": {
                "arm_a_naive_fsr": {"bias": -0.060, "rmse": 0.078, "empirical_se": 0.050, "model_se_mean": 0.049, "coverage": 0.79},
                "arm_b_croon_fsr": {"bias": -0.095, "rmse": 0.108, "empirical_se": 0.051, "model_se_mean": 0.050, "coverage": 0.60},
                "arm_c_complete_case": {"bias": 0.001, "rmse": 0.050, "empirical_se": 0.050, "model_se_mean": 0.050, "coverage": 0.95},
                "arm_d_mice_rubin": {"bias": 0.001, "rmse": 0.050, "empirical_se": 0.050, "model_se_mean": 0.050, "coverage": 0.95},
            },
            "stress_mar": {
                "arm_a_naive_fsr": {"bias": -0.080, "rmse": 0.094, "empirical_se": 0.050, "model_se_mean": 0.049, "coverage": 0.65},
                "arm_b_croon_fsr": {"bias": -0.125, "rmse": 0.135, "empirical_se": 0.051, "model_se_mean": 0.050, "coverage": 0.40},
                "arm_c_complete_case": {"bias": 0.045, "rmse": 0.067, "empirical_se": 0.050, "model_se_mean": 0.050, "coverage": 0.84},
                "arm_d_mice_rubin": {"bias": 0.045, "rmse": 0.067, "empirical_se": 0.050, "model_se_mean": 0.050, "coverage": 0.84},
            },
        },
        "empirical_illustration": {
            "dataset_id": "TIMSS_2023",
            "arm_estimates": {
                "arm_a_naive_fsr": {"estimate": 30.623000, "se": 1.412},
                "arm_b_croon_fsr": {"estimate": 30.623000, "se": 1.488},
            },
        },
    }
    rep = evaluate_sanity_on_results(defective_res)
    assert rep.passed is False
    codes = {v.code for v in rep.violations}
    assert "BIAS_CORRECTED_ARM_WORSE_THAN_NAIVE" in codes
    assert "PAIRWISE_DUPLICATE_ARM_BUG" in codes
    assert "EMPIRICAL_ARM_CLONE_BUG" in codes

    # 2. Legitimate variance-only comparators (`ols_cr1` vs `ols_cr2`) share point estimates by theorem, with distinct SEs -> PASS!
    valid_var_res = {
        "replications_executed": 100,
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols_cr1": {"bias": 0.002, "rmse": 0.050, "empirical_se": 0.050, "model_se_mean": 0.046, "coverage": 0.92},
                "arm_b_ols_cr2": {"bias": 0.002, "rmse": 0.050, "empirical_se": 0.050, "model_se_mean": 0.051, "coverage": 0.95},
            },
            "stress_small_g": {
                "arm_a_ols_cr1": {"bias": 0.003, "rmse": 0.080, "empirical_se": 0.080, "model_se_mean": 0.058, "coverage": 0.83},
                "arm_b_ols_cr2": {"bias": 0.003, "rmse": 0.080, "empirical_se": 0.080, "model_se_mean": 0.079, "coverage": 0.945},
            },
        },
        "empirical_illustration": {
            "dataset_id": "Project_STAR",
            "arm_estimates": {
                "arm_a_ols_cr1": {"estimate": 0.2145, "se": 0.0381},
                "arm_b_ols_cr2": {"estimate": 0.2145, "se": 0.0442},
            },
        },
    }
    rep_valid = evaluate_sanity_on_results(valid_var_res)
    assert rep_valid.passed is True


def test_table_figure_desync_catches_exploding_singular_matrix_plot(tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text(
        json.dumps({"primary_estimate": 0.18, "att": 0.21}),
        encoding="utf-8",
    )
    (tmp_path / "fig_event_study.json").write_text(
        json.dumps({"event_times": [-2, -1, 0, 1], "estimates": [0.01, 0.0, 0.19, 1.42e13]}),
        encoding="utf-8",
    )
    viols = verify_table_figure_value_consistency(tmp_path)
    assert any(v.code == "DISPLAY_METADATA_TABLE_DESYNC" for v in viols)


def test_confirmatory_replication_gate_blocks_underpowered_m3_run(tmp_path: Path) -> None:
    cdir = tmp_path / "m3_underpowered"
    cdir.mkdir(parents=True)
    proto = SimulationProtocol(
        title="Underpowered M3 Test",
        gap_type="neutral_comparison",
        aims="Evaluate clustered estimators",
        data_generating_mechanism="Clustered DGP",
        estimands="iATE = 0.25",
        methods="arm_a_ols vs arm_b_cw_aipw",
        performance_measures=(PerformanceTarget(measure="95% coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(101, 102),
        software="Python 3.12",
        gap_memo_sha256="a" * 64,
    )
    assert proto.replications == 1900
    p_sha = proto.digest()
    (cdir / "frozen_protocol.json").write_text(json.dumps(proto.frozen_record()), encoding="utf-8")
    (cdir / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": p_sha,
                "replications_executed": 250,  # M3 underpowered 250 < 1900!
                "simulation_cells": {
                    "null_baseline": {
                        "arm_a_ols": {"bias": 0.0, "rmse": 0.05, "empirical_se": 0.05, "model_se_mean": 0.05, "coverage": 0.95},
                        "arm_b_cw_aipw": {"bias": 0.0, "rmse": 0.052, "empirical_se": 0.052, "model_se_mean": 0.052, "coverage": 0.95},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (cdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
    (cdir / "v7_posthoc_falsifier_deepseek.json").write_text(json.dumps({"clean": True, "n_errors": 0}), encoding="utf-8")
    (cdir / "paper.pdf").write_bytes(b"%PDF-1.4\n%stub\n")

    kg_path = tmp_path / "kg.yaml"
    ok, reasons, _ = admit_methodological_finding(kg_path, cdir, study_id="m3_bad")
    assert ok is False
    assert any("Underpowered exploratory run" in r for r in reasons)

    plug = tmp_path / "plug.py"
    plug.write_text("def estimate(df, spec):\n    return {'estimate': 0.25, 'se': 0.05}\n", encoding="utf-8")
    reg = CertifiedEstimatorRegistry(tmp_path / "est_reg")
    with pytest.raises(ValueError, match="underpowered exploratory run"):
        reg.register_from_methodological_study(
            cdir,
            estimator_id="cw_aipw_bad",
            arm_id="arm_b_cw_aipw",
            plugin_script_path=plug,
            entrypoint_fn="estimate",
        )


def test_stochastic_mi_rubin_and_declared_empirical_sensitivities(tmp_path: Path) -> None:
    rng = np.random.default_rng(202610)
    n = 360
    clusters = np.repeat(np.arange(36), 10)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    ps = 1.0 / (1.0 + np.exp(-(0.6 * x1 - 0.4 * x2)))
    d = rng.binomial(1, ps, n).astype(float)
    y = 0.45 * d + 0.5 * x1 - 0.3 * x2 + rng.normal(0.0, 0.8, n)
    weights = np.exp(0.25 * x1)

    # Inject 20% MAR missingness in y and x2
    y_obs = y.copy()
    x2_obs = x2.copy()
    miss_y = rng.uniform(size=n) < (0.12 + 0.14 * (x1 > 0))
    miss_x2 = rng.uniform(size=n) < 0.15
    y_obs[miss_y] = np.nan
    x2_obs[miss_x2] = np.nan

    df = pd.DataFrame(
        {
            "y": y_obs,
            "treat": d,
            "x1": x1,
            "x2": x2_obs,
            "school_id": clusters,
            "w_stu": weights,
        }
    )
    mi = run_mi_rubin_causal_sensitivity(
        df,
        outcome_col="y",
        treatment_col="treat",
        covariate_cols=("x1", "x2"),
        cluster_col="school_id",
        weight_col="w_stu",
        m_imputations=5,
    )
    assert mi["m_imputations"] == 5
    assert mi["n_missing_cells_imputed"] > 30
    assert mi["between_imputation_var"] > 0.0, "Stochastic MI must exhibit strictly positive between-imputation variance"
    assert len(set(mi["imputation_estimates"])) >= 4
    assert 0.15 <= mi["estimate"] <= 0.75

    out_json = tmp_path / "sensitivity_results.json"
    sens = execute_declared_empirical_sensitivities(
        df,
        outcome_col="y",
        treatment_col="treat",
        covariate_cols=("x1", "x2"),
        cluster_col="school_id",
        weight_col="w_stu",
        declared_plan=(
            "Multiple imputation (M=5) with Rubin pooling",
            "Propensity overlap trimming [0.10, 0.90] AIPW",
            "E-value and Cinelli-Hazlett omitted-variable sensitivity bounds",
            "Survey-weighted vs unweighted DuMouchel-Duncan contrast",
        ),
        output_path=out_json,
    )
    assert out_json.is_file()
    assert sens["unexecuted_declared_checks"] == []
    assert len(sens["declared_plan_resolutions"]) == 4
    assert sens["unmeasured_confounding_bounds"]["e_value_point"] > 1.2
    assert sens["overlap_trimmed_aipw"]["n_retained"] > 100
