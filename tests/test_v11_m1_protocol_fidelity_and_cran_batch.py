"""QMARS v11.0.0 Milestone M1 Tests: Pre-Freeze Micro-Benchmarker, Python AST Protocol-Code
Fidelity Gate, and Single-Process Batch CRAN Monte Carlo Executors (`$0.00` API spend).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.research.llm_router import Phase2BudgetTracker, Phase2LLMRouter, StageRoute
from src.research.methods_review_gate import (
    METHODS_DIMENSIONS,
    score_methodological_study,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.protocol_fidelity import (
    prefreeze_micro_benchmark,
    reconcile_protocol_before_freeze,
    verify_protocol_code_ast_fidelity,
)
from src.research.reference_packages import (
    detect_available_reference_packages,
    run_cran_monte_carlo_batch,
)


def _sample_protocol(*, n_cells: int = 24, arms: tuple[str, ...] = ("arm_a_ols", "arm_b_reml_mixedlm")) -> SimulationProtocol:
    return SimulationProtocol(
        title="Clustered REML versus OLS Comparison",
        gap_type="neutral_comparison",
        aims="Compare OLS and REML linear mixed model across unbalanced cluster designs.",
        data_generating_mechanism=f"{n_cells}-cell crossed factorial grid varying cluster count G and ICC.",
        estimands="Cluster-average treatment contrast tau = 0.30.",
        methods=" ".join(arms),
        performance_measures=(PerformanceTarget(measure="coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261218,),
        software="Python 3.12 + statsmodels + CRAN lme4/clubSandwich",
        gap_memo_sha256="a" * 64,
        extra={
            "arms": list(arms),
            "dgp_cells": [f"cell_{i + 1:02d}" for i in range(n_cells)],
        },
    )


def test_m1_prefreeze_micro_benchmark_and_reconcile_before_freeze() -> None:
    proto = _sample_protocol(n_cells=54, arms=("arm_a_ols", "arm_b_slow", "arm_c_broken"))

    def _fast_arm(seed: int, _cell: str) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        return {"estimate": float(rng.normal(0.30, 0.05)), "se": 0.05}

    def _slow_arm(seed: int, _cell: str) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        mat = rng.normal(size=(180, 180))
        _u, s, _vt = np.linalg.svd(mat)
        return {"estimate": float(0.30 + 1e-6 * s[0]), "se": 0.05}

    def _unstable_arm(_seed: int, _cell: str) -> dict[str, float]:
        return {"estimate": float("nan"), "se": 0.0}

    bench = prefreeze_micro_benchmark(
        proto,
        {
            "arm_a_ols": _fast_arm,
            "arm_b_slow": _slow_arm,
            "arm_c_broken": _unstable_arm,
        },
        probe_reps=4,
        max_budget_sec=15.0,
        n_workers=1,
    )
    assert not bench.within_budget
    assert "arm_c_broken" in bench.flagged_unstable_arms
    assert "arm_b_slow" in bench.flagged_slow_arms
    assert bench.recommended_max_cells < 54

    reconciled = reconcile_protocol_before_freeze(
        proto,
        bench,
        arm_fallback_renames={"arm_b_slow": "arm_b_cran_batch_lmer"},
        min_cells=12,
    )
    assert "arm_c_broken" not in reconciled.extra["arms"]
    assert "arm_b_cran_batch_lmer" in reconciled.extra["arms"]
    assert 12 <= len(reconciled.extra["dgp_cells"]) < 54
    assert f"{len(reconciled.extra['dgp_cells'])}-cell" in reconciled.data_generating_mechanism
    # Digest changes deterministically BEFORE freeze, preventing post-freeze drift
    assert reconciled.digest() != proto.digest()


def test_m1_ast_protocol_fidelity_catches_silent_dl_for_reml_and_cell_truncation(tmp_path: Path) -> None:
    proto = _sample_protocol(n_cells=18, arms=("arm_a_ols", "arm_b_reml_mixedlm", "arm_c_bootstrap"))
    p_sha = proto.digest()
    (tmp_path / "frozen_protocol.json").write_text(
        json.dumps({"protocol": proto.to_dict(), "protocol_sha256": p_sha}, indent=2),
        encoding="utf-8",
    )
    # 1. Defective execution: only 12 of 18 cells, arm_c_bootstrap dropped, and DerSimonian-Laird closed-form used instead of REML MixedLM!
    (tmp_path / "generated_sim.py").write_text(
        "import numpy as np\n"
        "def fit_arm_b(y, x, g):\n"
        "    # Closed-form DerSimonian-Laird moment estimator instead of REML\n"
        "    dl_tau2 = max(0.0, np.var(y) - 0.1)\n"
        "    return float(np.mean(y)), float(np.sqrt(dl_tau2 / len(y)))\n",
        encoding="utf-8",
    )
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": p_sha,
                "replications_executed": 1900,
                "methods": ["arm_a_ols", "arm_b_reml_mixedlm"],
                "simulation_cells": {f"cell_{i + 1:02d}": {"arm_a_ols": {"rmse": 0.05}, "arm_b_reml_mixedlm": {"rmse": 0.04}} for i in range(12)},
            }
        ),
        encoding="utf-8",
    )
    rep_bad = verify_protocol_code_ast_fidelity(tmp_path)
    assert not rep_bad.passed
    bad_codes = {f.code for f in rep_bad.findings}
    assert "CELL_COUNT_DRIFT_VS_PROTOCOL" in bad_codes
    assert "DECLARED_ARMS_DROPPED_POST_FREEZE" in bad_codes
    assert "SILENT_APPROXIMATION_REML_TO_CLOSED_FORM" in bad_codes

    # Verify methods_review_gate applies deterministic cap & veto when protocol_fidelity_report.json fails ($0 mock router)
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\\begin{document}\\section{Intro}Valid prose.\\end{document}",
        encoding="utf-8",
    )

    def _mock_reviewer(_st: str, _s: str, _u: str, _rt: StageRoute) -> str:
        return json.dumps({"scores": dict.fromkeys(METHODS_DIMENSIONS, 8.2), "summary": "Mock high scores."})

    router = Phase2LLMRouter(budget=Phase2BudgetTracker(total_cap_usd=1.0), mock_caller=_mock_reviewer)
    gate = score_methodological_study(tmp_path, router=router, n_reviews=1)
    assert not gate.passed
    assert gate.dimension_medians["mathematical_and_algorithmic_fidelity"] <= 3.5
    assert any("PROTOCOL_CODE_FIDELITY_DRIFT" in v for v in gate.hard_veto_reasons)
    assert router.mock_caller is not None

    # 2. Faithful execution: all 18 cells, matching arms, genuine CRAN lme4_cr2 / statsmodels MixedLM
    proto_clean = _sample_protocol(n_cells=18, arms=("arm_a_ols", "arm_b_reml_mixedlm"))
    p_clean_sha = proto_clean.digest()
    (tmp_path / "frozen_protocol.json").write_text(
        json.dumps({"protocol": proto_clean.to_dict(), "protocol_sha256": p_clean_sha}, indent=2),
        encoding="utf-8",
    )
    (tmp_path / "generated_sim.py").write_text(
        "from src.research.reference_packages import run_cran_monte_carlo_batch\n"
        "def run_batch(dfs):\n"
        "    return run_cran_monte_carlo_batch(dfs, estimator='lme4_cr2', outcome_col='y', predictor_cols=['treat'], cluster_col='g')\n",
        encoding="utf-8",
    )
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": p_clean_sha,
                "replications_executed": 1900,
                "methods": ["arm_a_ols", "arm_b_reml_mixedlm"],
                "simulation_cells": {f"cell_{i + 1:02d}": {"arm_a_ols": {"rmse": 0.05}, "arm_b_reml_mixedlm": {"rmse": 0.04}} for i in range(18)},
            }
        ),
        encoding="utf-8",
    )
    rep_ok = verify_protocol_code_ast_fidelity(tmp_path)
    assert rep_ok.passed
    assert rep_ok.fidelity_score == 10.0
    assert "lme4_cr2" in rep_ok.cran_engines_detected


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Local Rscript not installed")
def test_m1_live_cran_batch_monte_carlo_executors() -> None:
    cat = detect_available_reference_packages(force_refresh=True)
    assert cat["r_runtime_available"]
    cran = cat["cran_packages"]

    rng = np.random.default_rng(20261218)
    true_tau = 0.40
    # Build 12 Monte Carlo replications of unbalanced 14-cluster data
    dfs_clustered: list[pd.DataFrame] = []
    for _ in range(12):
        rows = []
        for g in range(14):
            n_g = 8 if g < 10 else 28
            u_g = rng.normal(0.0, 0.35)
            tr_g = float(g % 2)
            for _i in range(n_g):
                x1 = rng.normal(0.0, 1.0)
                y = 1.0 + true_tau * tr_g + 0.5 * x1 + u_g + rng.normal(0.0, 0.8)
                rows.append({"y": y, "treat": tr_g, "x1": x1, "cluster_id": f"G{g:02d}", "strata_id": g // 4, "wt": 1.0 + 0.3 * (g % 3)})
        dfs_clustered.append(pd.DataFrame(rows))

    if cran["lme4"]["available"] and cran["clubSandwich"]["available"]:
        res_cr2 = run_cran_monte_carlo_batch(
            dfs_clustered,
            estimator="lme4_cr2",
            outcome_col="y",
            predictor_cols=("treat", "x1"),
            focal_param="treat",
            cluster_col="cluster_id",
            n_cores=2,
            true_value=true_tau,
            dgp_id="small_g14_unbalanced",
            method_id="arm_cran_lme4_cr2",
        )
        assert res_cr2["n_converged"] == 12
        assert "lme4=" in res_cr2["version"]
        assert "clubSandwich=" in res_cr2["version"]
        assert abs(res_cr2["cell_metrics"]["mean_estimate"] - true_tau) < 0.25
        assert 0.50 <= res_cr2["cell_metrics"]["satterthwaite_or_design_ci_coverage"] <= 1.0

    if cran["survey"]["available"]:
        res_svy = run_cran_monte_carlo_batch(
            dfs_clustered,
            estimator="survey_glm",
            outcome_col="y",
            predictor_cols=("treat", "x1"),
            focal_param="treat",
            cluster_col="cluster_id",
            strata_col="strata_id",
            weight_col="wt",
            true_value=true_tau,
        )
        assert res_svy["n_converged"] == 12
        assert abs(res_svy["cell_metrics"]["mean_estimate"] - true_tau) < 0.30

    if cran["lavaan"]["available"]:
        dfs_sem: list[pd.DataFrame] = []
        for _ in range(6):
            n_s = 180
            eta_x = rng.normal(0.0, 1.0, size=n_s)
            eta_y = 0.55 * eta_x + rng.normal(0.0, 0.7, size=n_s)
            dfs_sem.append(
                pd.DataFrame(
                    {
                        "x1": eta_x + rng.normal(0, 0.5, n_s),
                        "x2": 0.9 * eta_x + rng.normal(0, 0.5, n_s),
                        "x3": 1.1 * eta_x + rng.normal(0, 0.5, n_s),
                        "y1": eta_y + rng.normal(0, 0.5, n_s),
                        "y2": 0.95 * eta_y + rng.normal(0, 0.5, n_s),
                        "y3": 1.05 * eta_y + rng.normal(0, 0.5, n_s),
                    }
                )
            )
        res_sam = run_cran_monte_carlo_batch(
            dfs_sem,
            estimator="lavaan_sam_croon",
            x_items=("x1", "x2", "x3"),
            y_items=("y1", "y2", "y3"),
            true_value=0.55,
        )
        assert res_sam["n_converged"] == 6
        assert abs(res_sam["cell_metrics"]["mean_estimate"] - 0.55) < 0.20
