"""Milestone M2 unit & integration tests: `sim_primitives`, `reference_packages`, `sanity_oracle`, and `empirical_illustration`."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.numbers import inventory
from src.research.empirical_illustration import (
    inspect_dataset_profile,
    validate_generated_empirical_ast,
)
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.phase2_orchestrator import (
    _format_numbers_tex,
    execute_frozen_candidate,
    validate_generated_sim_ast,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.reference_packages import (
    detect_available_reference_packages,
    format_reference_packages_prompt_block,
)
from src.research.sanity_oracle import evaluate_sanity_on_results, run_sanity_oracle_subprocess
from src.research.sim_primitives import (
    apply_missingness_mechanism,
    calibrate_logistic_intercept,
    cluster_robust_ols_se,
    compute_cell_metrics_with_mcse,
    compute_pairwise_contrasts,
    generate_clustered_panel,
    generate_likert_irt_responses,
)
from src.research.v7_bridge import gap_memo_digest, red_team_and_freeze_protocol

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sim_primitives_mcse_and_paired_contrasts_against_analytical_ground_truth() -> None:
    rng = np.random.default_rng(20261216)
    r = 4000
    theta = 1.25
    sigma = 0.40
    est_a = rng.normal(loc=theta, scale=sigma, size=r)
    se_a = np.full(r, sigma)

    cell = compute_cell_metrics_with_mcse(
        est_a,
        se_a,
        theta,
        dgp_id="null_baseline",
        dgp_label="Null Baseline",
        method="arm_a_ols",
        nominal_coverage=0.95,
    )
    assert abs(cell.bias) < 0.02
    assert abs(cell.empirical_se - sigma) < 0.015
    assert abs(cell.bias_mcse - (sigma / math.sqrt(r))) < 0.001
    assert abs(cell.empirical_se_mcse - (sigma / math.sqrt(2.0 * (r - 1)))) < 0.001
    assert 0.935 <= cell.coverage <= 0.965
    assert cell.convergence_rate == 1.0
    assert cell.non_converged_count == 0

    # Non-converged NaN replicates should be counted & excluded cleanly
    est_with_nan = est_a.copy()
    est_with_nan[:40] = np.nan
    cell_nc = compute_cell_metrics_with_mcse(est_with_nan, se_a, theta, dgp_id="c1", method="m1")
    assert cell_nc.non_converged_count == 40
    assert abs(cell_nc.convergence_rate - 0.99) < 1e-9

    # Common-random-numbers paired contrast: Method B has small systematic bias +0.05 on SAME base noise
    est_b = est_a + 0.05 + rng.normal(0.0, 0.01, size=r)
    se_b = np.full(r, sigma)
    paired = compute_pairwise_contrasts(
        {"arm_a_ols": est_a, "arm_b_biased": est_b},
        theta,
        model_ses_by_method={"arm_a_ols": se_a, "arm_b_biased": se_b},
        dgp_id="null_baseline",
    )
    c0 = paired["contrasts"][0]
    # Paired bias MCSE (~0.01 / sqrt(4000) = 0.00016) is ~40x smaller than unpaired (~0.009)
    assert c0["mcse_delta_bias"] < 0.001
    assert c0["rmse_exceeds_2x_mcse"] is True
    assert c0["rmse_winner"] == "arm_a_ols"


def test_sim_primitives_dgp_builders_and_calibration() -> None:
    rng = np.random.default_rng(77)
    eta = rng.normal(0.0, 1.4, size=5000)
    alpha = calibrate_logistic_intercept(eta, target_rate=0.30, tol=1e-7)
    realized = float(np.mean(1.0 / (1.0 + np.exp(-(alpha + eta)))))
    assert abs(realized - 0.30) < 1e-6

    panel = generate_clustered_panel(
        rng, n_clusters=40, cluster_size=25, icc=0.20, informative_cluster_size=0.3, true_ate=0.6
    )
    assert len(panel["y"]) == len(panel["cluster_id"])
    X_des = np.column_stack([np.ones(len(panel["y"])), panel["treat"], panel["X"]])
    beta, *_ = np.linalg.lstsq(X_des, panel["y"], rcond=None)
    se_cr1 = cluster_robust_ols_se(X_des, panel["y"] - X_des @ beta, panel["cluster_id"])
    assert se_cr1.shape == (4,)
    assert np.all(se_cr1 > 0.0)

    miss = apply_missingness_mechanism(
        rng, panel["y"], panel["X"], mechanism="MNAR", target_missing_rate=0.35
    )
    assert abs(miss["realized_missing_rate"] - 0.35) < 0.04
    assert int(np.isnan(miss["y_obs"]).sum()) == int((~miss["observed_mask"]).sum())

    irt = generate_likert_irt_responses(rng, n_examinees=300, n_items=8, n_categories=5, dif_items=(0, 1), dif_shift=0.5)
    assert irt["responses"].shape == (300, 8)
    assert int(irt["responses"].min()) >= 0 and int(irt["responses"].max()) <= 4


def test_reference_packages_catalog_and_ast_whitelist() -> None:
    cat = detect_available_reference_packages()
    for req_py in ("numpy", "scipy", "pandas", "sklearn", "statsmodels"):
        assert cat["python_packages"][req_py]["available"] is True

    prompt_blk = format_reference_packages_prompt_block(cat)
    assert "AVAILABLE VERIFIED REFERENCE IMPLEMENTATIONS" in prompt_blk
    assert "compute_cell_metrics_with_mcse" in prompt_blk

    valid_sim_code = (
        "import os\n"
        "import statsmodels.api as sm\n"
        "from src.research.protocol import protocol_from_dict, verify_frozen\n"
        "from src.research.sim_primitives import compute_cell_metrics_with_mcse, compute_pairwise_contrasts\n"
        "from src.research.reference_packages import detect_available_reference_packages\n"
        "def run_study(frozen_protocol_path, output_dir, replications=None):\n"
        "    verify_frozen(None, '')\n"
        "    return {}\n"
    )
    assert validate_generated_sim_ast(valid_sim_code) == []

    forbidden_emp = "import subprocess\nfrom src.research.protocol import verify_frozen\ndef run_empirical(): pass\n"
    assert any("Forbidden import" in e for e in validate_generated_empirical_ast(forbidden_emp))


def test_sanity_oracle_catches_all_four_planted_strawman_bugs() -> None:
    def _cell(emp_se: float, mod_se: float, conv: float = 1.0, bias: float = 0.01, rmse: float = 0.10) -> dict[str, Any]:
        return {
            "dgp_label": "Null Baseline",
            "bias": bias,
            "bias_mcse": 0.01,
            "rmse": rmse,
            "rmse_mcse": 0.01,
            "empirical_se": emp_se,
            "empirical_se_mcse": 0.01,
            "model_se_mean": mod_se,
            "coverage": 0.95,
            "coverage_mcse": 0.02,
            "convergence_rate": conv,
        }

    # 1. Healthy baseline passes
    healthy = {
        "replications_executed": 25,
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols": _cell(0.10, 0.102, bias=0.005, rmse=0.100),
                "arm_b_dr": _cell(0.11, 0.108, bias=0.003, rmse=0.110),
                "arm_o_oracle": _cell(0.08, 0.080, bias=0.001, rmse=0.080),
            }
        },
    }
    rep_ok = evaluate_sanity_on_results(healthy)
    assert rep_ok.passed is True
    assert len(rep_ok.violations) == 0

    # 2. Constant estimator bug (empirical_se == 0 on non-Oracle arm)
    planted_const = json.loads(json.dumps(healthy))
    planted_const["simulation_cells"]["null_baseline"]["arm_a_ols"]["empirical_se"] = 0.0
    rep_const = evaluate_sanity_on_results(planted_const)
    assert rep_const.passed is False
    assert any(v.code == "CONSTANT_ESTIMATOR_BUG" for v in rep_const.violations)

    # 3. Low baseline convergence (< 0.80)
    planted_conv = json.loads(json.dumps(healthy))
    planted_conv["simulation_cells"]["null_baseline"]["arm_b_dr"]["convergence_rate"] = 0.65
    rep_conv = evaluate_sanity_on_results(planted_conv)
    assert rep_conv.passed is False
    assert any(v.code == "LOW_BASELINE_CONVERGENCE" for v in rep_conv.violations)

    # 4. Broken 5x variance formula (model_se = 10x empirical_se)
    planted_se = json.loads(json.dumps(healthy))
    planted_se["simulation_cells"]["null_baseline"]["arm_a_ols"]["model_se_mean"] = 0.95  # 9.5x of 0.10
    rep_se = evaluate_sanity_on_results(planted_se)
    assert rep_se.passed is False
    assert any(v.code == "BROKEN_VARIANCE_FORMULA_5X" for v in rep_se.violations)

    # 5. Copy-paste duplicate arm bug (all non-Oracle arms bit-identical)
    planted_dup = {
        "replications_executed": 25,
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols": _cell(0.10, 0.10, bias=0.012345, rmse=0.101234),
                "arm_b_dr": _cell(0.10, 0.10, bias=0.012345, rmse=0.101234),
            }
        },
    }
    rep_dup = evaluate_sanity_on_results(planted_dup)
    assert rep_dup.passed is False
    assert any(v.code == "DUPLICATE_COPY_PASTE_ARMS" for v in rep_dup.violations)


def _make_synthetic_clustered_csv(path: Path) -> Path:
    rng = np.random.default_rng(1234)
    n = 360
    school_id = np.repeat(np.arange(1, 37), 10)
    u = rng.normal(0.0, 0.5, size=36)[school_id - 1]
    x1 = rng.normal(0.0, 1.0, size=n) + 0.4 * u
    x2 = rng.normal(0.0, 1.0, size=n)
    treat = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-(0.6 * x1 + 0.5 * u))))).astype(int)
    math_score = 50.0 + 4.0 * treat + 3.0 * x1 - 1.5 * x2 + 4.0 * u + rng.normal(0.0, 5.0, size=n)
    stu_wgt = rng.uniform(0.6, 1.8, size=n)
    # Plant a few NCES-style -9 sentinel missing codes to verify sentinel cleaning
    math_score[:8] = -9.0
    df = pd.DataFrame(
        {
            "school_id": school_id,
            "stu_wgt": np.round(stu_wgt, 4),
            "math_score": np.round(math_score, 4),
            "tutoring_treat": treat,
            "prior_ach": np.round(x1, 4),
            "ses_index": np.round(x2, 4),
        }
    )
    df.to_csv(path, index=False)
    return path


def test_codegen_self_heal_via_sanity_oracle_and_dual_sim_plus_empirical_execution(tmp_path: Path) -> None:
    fixture_csv = _make_synthetic_clustered_csv(tmp_path / "fixture_clustered_survey.csv")

    # Verify zero raw respondent values leak into DatasetIllustrationProfile.to_prompt_dict()
    prof = inspect_dataset_profile("fixture_clustered_survey", REPO_ROOT, data_path_override=fixture_csv)
    prompt_json = json.dumps(prof.to_prompt_dict())
    assert prof.raw_n == 360
    assert "school_id" in prof.cluster_candidates
    assert "stu_wgt" in prof.weight_candidates
    assert "50." not in prompt_json  # zero raw numeric outcome values in prompt dict!

    # Freeze an approved GapMemo + SimulationProtocol
    memo = GapMemo(
        candidate_contribution="Neutral comparison of OLS vs cluster-adjusted and doubly robust estimators.",
        gap_type="neutral_comparison",
        estimand="Population average treatment effect theta = 0.50.",
        assumptions=("Cluster exchangeability", "Conditional ignorability"),
        failure_evidence="Naive i.i.d. SEs undercover under clustering.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Morris et al. (2019)",
                contribution="ADEMP simulation standards.",
                leaves_open="Clustered empirical pairing.",
                resolves="doi:10.1002/sim.8086",
            ),
        ),
        what_simulation_would_show="Coverage and RMSE across null and clustered regimes.",
        what_real_data_would_show="Method sensitivity on clustered survey data.",
        success_criteria=("Nominal 95% coverage in baseline",),
        kill_criteria=("Abort if i.i.d. SE achieves 95% coverage at ICC=0.3",),
        when_the_new_method_should_not_win=("Null ICC=0 baseline where OLS is Gauss-Markov optimal",),
        sign_off="approved",
        sign_off_note="M2 unit test approval",
    )
    memo_sha = gap_memo_digest(memo)
    proto = SimulationProtocol(
        title="Clustered Estimators Neutral Comparison",
        gap_type="neutral_comparison",
        aims="Compare arm_a_unadj, arm_b_ols, and arm_c_dr neutrally.",
        data_generating_mechanism="Null i.i.d. baseline and clustered confounded regime.",
        estimands="Population ATE = 0.50.",
        methods="arm_a_unadj vs arm_b_ols vs arm_c_dr.",
        performance_measures=(PerformanceTarget(measure="95% CI coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261216, 20261217),
        software="Python 3.12, NumPy, SciPy, scikit-learn",
        gap_memo_sha256=memo_sha,
        neutral_comparison=True,
        confounding_or_bias_scenarios=("Null baseline", "Clustered confounding"),
        extra={
            "arms": ["arm_a_unadj", "arm_b_ols", "arm_c_dr", "arm_o_oracle"],
            "dgp_cells": ["null_baseline", "clustered_stress"],
            "recommended_dataset": "fixture_clustered_survey",
            "nominal_coverage": 0.95,
        },
    )
    cdir = tmp_path / "cand_01"
    red_team_and_freeze_protocol(proto, memo, output_dir=cdir)

    # Mock sim_codegen: Attempt 1 plants a 20x broken SE strawman bug -> Sanity Oracle catches it -> Attempt 2 fixes it!
    bad_script = '''import argparse, json, os
from pathlib import Path
import numpy as np
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.v7_bridge import SimulationResultsContract
from src.research.sim_primitives import compute_cell_metrics_with_mcse

def run_study(frozen_protocol_path: str, output_dir: str, replications: int | None = None) -> dict:
    raw = json.loads(Path(frozen_protocol_path).read_text(encoding="utf-8"))
    proto_sha = str(raw["protocol_sha256"])
    protocol = protocol_from_dict(raw["protocol"])
    if not verify_frozen(protocol, proto_sha):
        raise RuntimeError("SHA mismatch")
    R = int(replications or protocol.replications)
    scale = float(os.environ.get("QMARS_SAMPLE_SIZE_SCALE", "1.0"))
    n = int(round(120 * scale))
    rng = np.random.default_rng(42)
    dgp_cells = list(protocol.extra.get("dgp_cells") or ["null_baseline"])
    arms = list(protocol.extra.get("arms") or ["arm_a_unadj", "arm_b_ols"])
    cells = []
    for cid in dgp_cells:
        for arm in arms:
            sd = (0.15 if arm == "arm_a_unadj" else 0.11) / np.sqrt(scale)
            est = rng.normal(0.5, sd, size=R)
            # PLANTED BUG: model_se is 20x too large on arm_a_unadj!
            se_val = 3.0 if arm == "arm_a_unadj" else sd
            cells.append(compute_cell_metrics_with_mcse(est, np.full(R, se_val), 0.5, dgp_id=cid, dgp_label=cid, method=arm))
    dev = R != protocol.replications
    contract = SimulationResultsContract(
        protocol_sha256=proto_sha, gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title, gap_type=protocol.gap_type, estimand=protocol.estimands,
        replications_executed=R, cells=tuple(cells), exploratory_deviation=dev,
        deviations=(f"Executed {R} vs frozen {protocol.replications}",) if dev else (),
    )
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    res = contract.to_v7_results_object()
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "research_spec.json").write_text(json.dumps(contract.to_v7_research_spec(protocol), indent=2), encoding="utf-8")
    (out / "data_report.json").write_text(json.dumps(contract.to_v7_data_report(), indent=2), encoding="utf-8")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-protocol", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--replications", type=int, default=None)
    a = ap.parse_args()
    run_study(a.frozen_protocol, a.output_dir, a.replications)
'''
    good_script = bad_script.replace('se_val = 3.0 if arm == "arm_a_unadj" else sd', "se_val = sd")

    calls = {"sim_codegen": 0}

    def _mock_codegen(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        if stage == "sim_codegen":
            calls["sim_codegen"] += 1
            if calls["sim_codegen"] == 1:
                return bad_script
            assert "BROKEN_VARIANCE_FORMULA_5X" in usr_p
            return good_script
        return "{}"

    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(),
        mock_caller=_mock_codegen,
    )
    ex = execute_frozen_candidate(
        candidate_dir=cdir,
        router=router,
        dry_run_reps=40,
        smoke_reps=15,
        sanity_reps=25,
        run_empirical=True,
        empirical_data_path=fixture_csv,
    )

    # Attempt 1 was rejected by Sanity Oracle; Attempt 2 self-healed and passed!
    assert calls["sim_codegen"] == 2
    assert ex["sanity_oracle_passed"] is True
    assert ex["empirical_illustrated"] is True
    assert (cdir / "sanity_oracle_report.json").is_file()
    sanity_disk = json.loads((cdir / "sanity_oracle_report.json").read_text(encoding="utf-8"))
    assert sanity_disk["passed"] is True
    assert sanity_disk["n_small_vs_large_checked"] is True

    # Both Table 1 & Table 2 and Figure 1 & Figure 2 exist with 0 unresolved \val{} macros!
    assert (cdir / "tables" / "sim_tab1_performance.tex").is_file()
    assert (cdir / "tables" / "emp_tab2_illustration.tex").is_file()
    assert (cdir / "figures" / "sim_fig1_performance.pdf").is_file()
    assert (cdir / "figures" / "emp_fig2_illustration.pdf").is_file()

    results_obj = json.loads((cdir / "results.json").read_text(encoding="utf-8"))
    dr_obj = json.loads((cdir / "data_report.json").read_text(encoding="utf-8"))
    assert results_obj["empirical_illustration"]["raw_n"] == 360
    assert results_obj["empirical_illustration"]["analytic_n"] == 352  # 8 sentinel -9 rows dropped
    assert results_obj["empirical_illustration"]["n_clusters"] == 36

    entries = inventory(results_obj, dr_obj, max_macros=7000)
    _, rendered_map = _format_numbers_tex(entries)
    for t_name in ("sim_tab1_performance.tex", "emp_tab2_illustration.tex"):
        t_tex = (cdir / "tables" / t_name).read_text(encoding="utf-8")
        used_keys = re.findall(r"\\val\{([^{}]+)\}", t_tex)
        assert used_keys
        assert all(k in rendered_map for k in used_keys)


def test_sanity_oracle_subprocess_catches_timeout_cleanly(tmp_path: Path) -> None:
    slow_script = tmp_path / "slow_sim.py"
    slow_script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    frozen = tmp_path / "frozen_protocol.json"
    frozen.write_text("{}", encoding="utf-8")
    rep = run_sanity_oracle_subprocess(
        sim_script=slow_script,
        frozen_protocol_path=frozen,
        candidate_dir=tmp_path,
        repo_root=REPO_ROOT,
        sanity_reps=5,
        timeout_s=1,
    )
    assert rep.passed is False
    assert any(v.code == "SANITY_SUBPROCESS_TIMEOUT" for v in rep.violations)

