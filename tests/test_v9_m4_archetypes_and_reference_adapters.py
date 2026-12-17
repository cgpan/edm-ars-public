r"""Milestone M4 (V9) offline tests ($0 API calls):
- All 6 methodological study archetypes (`neutral_comparison`, `new_estimand`,
  `assumption_relaxation`, `computational_improvement`, `setting_transfer`, `software_tutorial`)
  in `src/research/archetypes.py`: contracts, prompt blocks, and `CLM_METH_ARCHETYPE_*` Claim Cards.
- Archetype diagnostics: `evaluate_root_n_consistency`, `compute_pareto_frontier` (with coverage
  adequacy filter), `compute_breakdown_crossover`, and sandboxed `verify_tutorial_code_listing`.
- Adaptive multi-display & Appendix overflow table (`tables/sim_tab_a1_full_grid.tex`) + Figure 3
  (`figures/sim_fig3_archetype.pdf`) when scenario x arm rows exceed single-page density.
- Canonical Python reference-package adapters (`ref_ols_cluster_robust`, `ref_mixedlm_random_intercept`,
  `ref_gee_exchangeable`, `ref_mice_rubin_pool` with Barnard-Rubin 1999 small-sample DOF).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.research.archetypes import (
    ARCHETYPE_CONTRACTS,
    build_adaptive_methodology_displays,
    compute_breakdown_crossover,
    compute_pareto_frontier,
    evaluate_root_n_consistency,
    format_archetype_prompt_block,
    verify_tutorial_code_listing,
)
from src.research.gap_discovery import GAP_TYPES
from src.research.methodology_claims import compile_methodology_claim_cards
from src.research.reference_packages import (
    format_reference_packages_prompt_block,
    ref_gee_exchangeable,
    ref_mice_rubin_pool,
    ref_mixedlm_random_intercept,
    ref_ols_cluster_robust,
)


def test_all_six_methodological_archetypes_contracts_diagnostics_and_claim_cards(tmp_path: Path) -> None:
    assert set(GAP_TYPES) == set(ARCHETYPE_CONTRACTS.keys())

    # 1. Verify distinct archetype prompt blocks & Claim Cards across all 6 GAP_TYPES
    seen_claim_ids: set[str] = set()
    for gtype in GAP_TYPES:
        blk = format_archetype_prompt_block(gtype, preregister=False)
        assert gtype in blk
        assert "Structured Monte Carlo" in blk
        cards = compile_methodology_claim_cards(
            spec={"gap_type": gtype, "estimand": "ATE = 0.50", "target_replications": 200},
            dr={"n_cells": 2},
            res={
                "gap_type": gtype,
                "protocol_sha256": "b" * 64,
                "gap_memo_sha256": "c" * 64,
                "replications_executed": 200,
                "target_replications": 200,
                "methods": ["arm_a_classical", "arm_b_proposed"],
                "simulation_cells": {
                    "scen_n250": {
                        "arm_a_classical": {"bias": 0.01, "emp_se": 0.20, "rmse": 0.20, "coverage": 0.95, "mean_runtime_sec": 0.05},
                        "arm_b_proposed": {"bias": 0.01, "emp_se": 0.22, "rmse": 0.22, "coverage": 0.95, "mean_runtime_sec": 0.02},
                    },
                    "scen_n1000": {
                        "arm_a_classical": {"bias": 0.12, "emp_se": 0.10, "rmse": 0.16, "coverage": 0.78, "mean_runtime_sec": 0.15},
                        "arm_b_proposed": {"bias": 0.004, "emp_se": 0.11, "rmse": 0.11, "coverage": 0.95, "mean_runtime_sec": 0.04},
                    },
                },
            },
            val_index={},
        )
        arch_cards = [c for c in cards if c["claim_id"].startswith("CLM_METH_ARCHETYPE_")]
        assert len(arch_cards) == 1
        seen_claim_ids.add(arch_cards[0]["claim_id"])
    assert len(seen_claim_ids) == 6

    # 2. Root-N consistency check (`new_estimand`)
    ok_rn = evaluate_root_n_consistency(
        {
            250: {"bias": 0.020, "emp_se": 0.200, "rmse": 0.201},
            1000: {"bias": 0.008, "emp_se": 0.101, "rmse": 0.101},
            4000: {"bias": 0.003, "emp_se": 0.050, "rmse": 0.050},
        }
    )
    assert ok_rn["verified"] is True
    bad_rn = evaluate_root_n_consistency(
        {
            250: {"bias": 0.18, "emp_se": 0.20, "rmse": 0.27},
            1000: {"bias": 0.19, "emp_se": 0.20, "rmse": 0.28},
        }
    )
    assert bad_rn["verified"] is False

    # 3. Accuracy-Runtime Pareto frontier (`computational_improvement`) filters out under-covering arms
    pareto = compute_pareto_frontier(
        {
            "fast_biased": {"rmse": 0.08, "mean_runtime_sec": 0.01, "coverage": 0.55},
            "fast_valid": {"rmse": 0.11, "mean_runtime_sec": 0.03, "coverage": 0.95},
            "accurate_slow": {"rmse": 0.09, "mean_runtime_sec": 0.20, "coverage": 0.95},
            "dominated_slow": {"rmse": 0.14, "mean_runtime_sec": 0.25, "coverage": 0.94},
        }
    )
    assert pareto["excluded_undercovering_arms"] == ["fast_biased"]
    assert pareto["pareto_optimal_arms"] == ["accurate_slow", "fast_valid"]

    # 4. Breakdown crossover (`assumption_relaxation`)
    cross = compute_breakdown_crossover(
        {
            "simulation_cells": {
                "delta_0_baseline": {
                    "parametric_ols": {"rmse": 0.08},
                    "semiparametric_dr": {"rmse": 0.09},
                },
                "delta_1_nonlinear": {
                    "parametric_ols": {"rmse": 0.24},
                    "semiparametric_dr": {"rmse": 0.10},
                },
            }
        },
        classical_arm="parametric_ols",
        relaxed_arm="semiparametric_dr",
    )
    assert cross["zero_violation_rmse_ratio"] == 1.125
    assert cross["relaxed_crossover_win_scenarios"] == ["delta_1_nonlinear"]
    assert cross["classical_win_or_tie_scenarios"] == ["delta_0_baseline"]

    # 5. Sandboxed `software_tutorial` code listing verification
    tut_ok = verify_tutorial_code_listing(
        "import numpy as np\n"
        "arr = np.array([1.0, 2.0, 3.0])\n"
        "TUTORIAL_OUTPUT = {'mean': float(arr.mean()), 'n': int(len(arr))}\n",
        work_dir=tmp_path / "tut_ok",
        expected_json_keys=("mean", "n"),
    )
    assert tut_ok["verified"] is True
    assert tut_ok["captured_output"] == {"mean": 2.0, "n": 3}


def test_adaptive_appendix_table_and_archetype_figure_generation(tmp_path: Path) -> None:
    # Build a 5-scenario x 3-arm = 15-row `computational_improvement` result (> 12-row threshold)
    sim_cells = {}
    for s_idx in range(1, 6):
        sim_cells[f"scale_{s_idx}"] = {
            f"arm_{a}": {
                "bias": 0.005 * a,
                "emp_se": 0.08 + 0.01 * a,
                "rmse": 0.085 + 0.01 * a,
                "coverage": 0.95,
                "mean_runtime_sec": 0.02 * a * s_idx,
            }
            for a in (1, 2, 3)
        }
    res_large = {"simulation_cells": sim_cells, "dgp_labels": {f"scale_{i}": f"Scale {i}" for i in range(1, 6)}}
    out_large = build_adaptive_methodology_displays(
        res_large,
        tmp_path / "large_comp",
        gap_type="computational_improvement",
        max_main_table_rows=12,
        preregister=False,
    )
    assert out_large["total_cell_arm_rows"] == 15
    assert out_large["appendix_full_grid_table"] is not None
    assert out_large["archetype_figure_3"] is not None

    app_tex = Path(out_large["appendix_full_grid_table"]).read_text(encoding="utf-8")
    assert r"\label{tab:sim_tab_a1_full_grid}" in app_tex
    assert r"\val{results.simulation_cells.scale_5.arm_3.rmse}" in app_tex
    assert "Evaluated Scenarios" in app_tex
    assert Path(out_large["archetype_figure_3"]).stat().st_size > 1000


def test_canonical_python_reference_package_adapters_recover_clustered_and_missing_data() -> None:
    prompt_blk = format_reference_packages_prompt_block()
    assert "ref_mixedlm_random_intercept" in prompt_blk
    assert "ref_mice_rubin_pool" in prompt_blk

    rng = np.random.default_rng(20261217)
    n_clusters, n_per = 40, 12
    n = n_clusters * n_per
    clusters = np.repeat(np.arange(n_clusters), n_per)
    u_g = np.repeat(rng.normal(0.0, 0.7, n_clusters), n_per)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    y = 1.2 + 0.60 * x1 - 0.30 * x2 + u_g + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "group": clusters})

    # 1. `ref_ols_cluster_robust`
    ols_res = ref_ols_cluster_robust(df[["x1", "x2"]].to_numpy(), y, cluster_ids=clusters)
    assert ols_res["cov_type"] == "cluster"
    assert abs(ols_res["params"][1] - 0.60) < 0.12

    # 2. `ref_mixedlm_random_intercept`
    mlm_res = ref_mixedlm_random_intercept(df, outcome_col="y", predictor_cols=["x1", "x2"], group_col="group")
    assert abs(mlm_res["params"]["x1"] - 0.60) < 0.10
    assert mlm_res["random_intercept_var"] > 0.15

    # 3. `ref_gee_exchangeable`
    gee_res = ref_gee_exchangeable(df, outcome_col="y", predictor_cols=["x1", "x2"], group_col="group")
    assert abs(gee_res["params"]["x1"] - 0.60) < 0.10

    # 4. `ref_mice_rubin_pool` under MAR missingness on `x1` (~20% missing)
    df_miss = df.copy()
    miss_prob = 1.0 / (1.0 + np.exp(-(-1.4 + 0.8 * x2)))
    miss_mask = rng.uniform(0.0, 1.0, n) < miss_prob
    df_miss.loc[miss_mask, "x1"] = np.nan
    mice_res = ref_mice_rubin_pool(
        df_miss,
        outcome_col="y",
        predictor_cols=["x1", "x2"],
        cluster_col="group",
        m=5,
        seed=101,
    )
    x1_pool = mice_res["params"]["x1"]
    assert x1_pool["ci_lower"] <= 0.60 <= x1_pool["ci_upper"]
    assert x1_pool["df_barnard_rubin"] > 2.0
