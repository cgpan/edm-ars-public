r"""Milestone M3 (V9) offline tests ($0 API calls):
- Domain-general empirical venues (`JASA_APPLICATIONS`, `PSYCHOLOGICAL_SCIENCE`, `AJE_EPIDEMIOLOGY`,
  `SMR_SOCIOLOGY`), pure-ASCII hygiene, and domain-parameterized framing (`preregister=False` default).
- Schema-only empirical gap discovery (`qmars discover --track empirical`), mandatory human `confirm`
  gate vs `--hands-off` mode, Stage 1 Red-Team pre-freeze patching, SHA-256 `frozen_empirical_design.json`
  + V7 `research_spec.json` emission, `CLM_EMP_DESIGN_PROVENANCE` deviation reconciliation, and
  `qmars verify-pipeline` tamper detection.
- Calibrated 7-D Empirical Peer-Review Gate (`score_empirical_study`) with deterministic ceiling caps
  on observational causal overclaiming in prediction designs and tampered design locks.
- Certified empirical causal estimators (`src/empirical_causal_designs.py` / `src/analysis_helpers.py`):
  - `staggered_did_att_gt` (Callaway-Sant'Anna group-time ATT, event-study & pre-trend Wald test)
  - `rd_local_linear_battery` (Sharp & Fuzzy RD, bias-corrected robust CI, density & covariate placebos)
  - `iv_2sls_battery` (Cluster-robust 2SLS, first-stage F, Anderson-Rubin weak-IV CI & DWH test).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmars.cli import main as qmars_main
from qmars.empirical_design import (
    build_domain_empirical_framing_block,
    load_dataset_schema_without_peeking,
    reconcile_empirical_deviations,
)
from qmars.kernel import UnifiedLLMRouter
from src.analysis_helpers import (
    iv_2sls_battery,
    rd_local_linear_battery,
    staggered_did_att_gt,
)
from src.numbers import inventory, render_macros
from src.research.empirical_review_gate import (
    EMPIRICAL_DIMENSIONS,
    score_empirical_study,
)
from src.research.llm_router import V8_DEFAULT_PROFILE_PATH, StageRoute
from src.research.v7_bridge import HumanSignOffRequiredError
from src.venues import available_venues, load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_new_empirical_venues_datasets_and_domain_framing_are_ascii_and_valid() -> None:
    new_venues = ("JASA_APPLICATIONS", "PSYCHOLOGICAL_SCIENCE", "AJE_EPIDEMIOLOGY", "SMR_SOCIOLOGY")
    all_v = set(available_venues(REPO_ROOT / "data_registry" / "venues"))
    assert set(new_venues) <= all_v

    for vname in new_venues:
        yp = REPO_ROOT / "data_registry" / "venues" / f"{vname.lower()}.yaml"
        assert all(b < 128 for b in yp.read_bytes()), f"Non-ASCII byte in {yp}"
        prof = load_venue(vname, REPO_ROOT / "data_registry" / "venues")
        assert prof.lsar_venue == vname
        assert prof.style == "journal"
        blk = build_domain_empirical_framing_block(domain="epidemiology", venue_profile=prof, preregister=False)
        assert "Standard Social-Science Framing" in blk
        assert "Do NOT use 'Preregistered Pre-Analysis Plan'" in blk

    for dname in ("staggered_policy_panel", "academic_probation_rd", "compulsory_schooling_iv"):
        dp = REPO_ROOT / "data_registry" / "datasets" / f"{dname}.yaml"
        assert all(b < 128 for b in dp.read_bytes()), f"Non-ASCII byte in {dp}"
        card = load_dataset_schema_without_peeking(dname, repo_root=REPO_ROOT)
        assert card["raw_data_peeked"] is False
        assert len(card["outcomes"]) >= 1
        assert len(card["common_pitfalls"]) >= 1


def test_empirical_discover_confirm_freeze_deviations_and_review_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _mock_emp_llm(stage: str, _sys: str, _usr: str, _rt: StageRoute) -> str:
        if stage == "gap_synthesis":
            return json.dumps(
                {
                    "candidates": [
                        {
                            "title": "Dynamic Effects of Staggered District Policy Rollout",
                            "research_question": "How do cohort-time policy effects evolve across adoption waves?",
                            "task_type": "causal_staggered_did",
                            "dataset_name": "staggered_policy_panel",
                            "domain": "public_policy",
                            "estimand": "Group-time average treatment effect ATT(g, t) and event-study profile.",
                            "outcome_variable": "outcome_y",
                            "treatment_or_focal_variable": "cohort_g",
                            "running_or_instrument_variable": "cohort_g",
                            "adjustment_set": ["baseline_x1", "baseline_x2", "leaky_post_var"],
                            "cluster_or_weight_variable": "cluster_id",
                            "identification_assumptions": ["Conditional parallel trends", "No anticipation"],
                            "primary_estimator": "staggered_did_att_gt",
                            "falsification_and_sensitivity_plan": ["Joint pre-trend Wald test", "Never-treated comparison"],
                            "subgroup_and_multiplicity_plan": "Holm-Bonferroni across baseline_x2 strata",
                            "nearest_neighbours": [{"citation": "Callaway & Sant'Anna (2021)", "resolves": "doi:10.1016/j.jeconom.2020.12.001"}],
                            "novelty_over_kg": "First dynamic event-study specification on this panel.",
                        }
                    ]
                }
            )
        if stage == "protocol_red_team":
            # Stage 1 Red-Team catches `leaky_post_var` not in baseline schema predictors and patches pre-freeze!
            return json.dumps(
                {
                    "verdict": "REVISE",
                    "issues": ["Drop leaky_post_var from pre-treatment adjustment set"],
                    "patched_adjustment_set": ["baseline_x1", "baseline_x2"],
                }
            )
        if stage == "methods_reviewer":
            return json.dumps({ "scores": {d: 7.8 for d in EMPIRICAL_DIMENSIONS} })
        return json.dumps({})

    router = UnifiedLLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_emp_llm)
    wdir = tmp_path / "emp_session"

    # 1. Discover empirical gaps (schema-only, zero raw row peeking)
    rc_d = qmars_main(
        [
            "discover",
            "--track",
            "empirical",
            "--dataset",
            "staggered_policy_panel",
            "--domain",
            "public_policy",
            "--venue",
            "JASA_APPLICATIONS",
            "--prompt",
            "Evaluate staggered policy adoption effects with clean not-yet-treated controls",
            "--work-dir",
            str(wdir),
        ],
        router=router,
    )
    assert rc_d == 0

    # 2. Default workflow MUST block `qmars run` before human `confirm`!
    with pytest.raises(HumanSignOffRequiredError):
        qmars_main(["run", "--work-dir", str(wdir), "--stages", "freeze"], router=router)

    # 3. Human `confirm` unlocks `freeze`
    assert qmars_main(["confirm", "--work-dir", str(wdir), "--select", "1"]) == 0
    assert qmars_main(["run", "--work-dir", str(wdir), "--stages", "freeze"], router=router) == 0

    cdir = wdir / "candidates" / "candidate_01"
    frozen_p = cdir / "frozen_empirical_design.json"
    spec_p = cdir / "research_spec.json"
    assert frozen_p.is_file() and spec_p.is_file()

    frozen_obj = json.loads(frozen_p.read_text(encoding="utf-8"))
    assert frozen_obj["patched_pre_freeze"] is True
    assert frozen_obj["design"]["adjustment_set"] == ["baseline_x1", "baseline_x2"]
    assert frozen_obj["design"]["preregister"] is False

    # 4. Simulate completed empirical artifacts + adaptive probe -> reconcile + provenance + 7-D review gate
    dr_obj = {"dataset_name": "staggered_policy_panel", "analytic_n": 1200}
    res_obj = {"overall_att": {"att": 1.85, "se": 0.14}}
    (cdir / "data_report.json").write_text(json.dumps(dr_obj, indent=2), encoding="utf-8")
    (cdir / "results.json").write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    (cdir / "numbers.tex").write_text(render_macros(inventory(res_obj, dr_obj)), encoding="utf-8")
    (cdir / "adaptive_probes.json").write_text(
        json.dumps({"probes": [{"probe_id": "never_treated_check", "trigger": "cohort size imbalance"}]}),
        encoding="utf-8",
    )
    (cdir / "claim_ledger.json").write_text(json.dumps({"cards": []}, indent=2), encoding="utf-8")
    (cdir / "paper.tex").write_text(
        r"Across $N = \val{data_report.analytic_n}$ units, overall ATT is \val{results.overall_att.att}." + "\n",
        encoding="utf-8",
    )
    (cdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")

    dev_rep = reconcile_empirical_deviations(cdir)
    assert dev_rep["design_lock_verified"] is True
    assert len(dev_rep["post_diagnostic_exploratory_probes"]) == 1
    ledger = json.loads((cdir / "claim_ledger.json").read_text(encoding="utf-8"))
    assert any(c["claim_id"] == "CLM_EMP_DESIGN_PROVENANCE" for c in ledger["cards"])

    assert qmars_main(["run", "--work-dir", str(wdir), "--stages", "reconcile,audit"], router=router) == 0
    gate_obj = json.loads((cdir / "v9_empirical_review_gate.json").read_text(encoding="utf-8"))
    assert gate_obj["passed"] is True
    assert gate_obj["overall_median"] >= 7.5

    capsys.readouterr()
    assert qmars_main(["verify-pipeline", "--run-dir", str(cdir)]) == 0

    # 5. Causal overclaim in a `prediction` study triggers deterministic ceiling cap (< 4.5 -> FAIL)
    pred_dir = tmp_path / "bad_pred"
    pred_dir.mkdir()
    (pred_dir / "research_spec.json").write_text(json.dumps({"task_type": "prediction"}), encoding="utf-8")
    (pred_dir / "paper.tex").write_text("Our gradient boosted model definitively causes higher graduation.", encoding="utf-8")
    bad_gate = score_empirical_study(pred_dir, router=router)
    assert bad_gate.passed is False
    assert "CAUSAL_OVERCLAIM_IN_NON_CAUSAL_DESIGN" in bad_gate.deterministic_flags


def test_certified_staggered_did_rd_and_iv_estimators_recover_ground_truth() -> None:
    rng = np.random.default_rng(20261217)

    # 1. Staggered DiD (`staggered_did_att_gt`): 3 groups (never=0, g=3, g=5), T=1..6, dynamic effects
    n_units = 450
    cohorts = np.repeat([0, 3, 5], n_units // 3)
    clusters = np.arange(n_units) // 10
    x1 = rng.normal(0.0, 1.0, n_units)
    u_alpha = rng.normal(0.0, 0.6, n_units) + 0.4 * (cohorts > 0)
    rows: list[dict[str, float | int]] = []
    for i in range(n_units):
        g = int(cohorts[i])
        for t in range(1, 7):
            tau = 0.0
            if g > 0 and t >= g:
                tau = 1.5 + 0.5 * (t - g)
            y_it = u_alpha[i] + 0.3 * t + 0.4 * x1[i] + tau + rng.normal(0.0, 0.35)
            rows.append(
                {
                    "unit_id": i,
                    "cluster_id": int(clusters[i]),
                    "period": t,
                    "cohort_g": g,
                    "baseline_x1": float(x1[i]),
                    "outcome_y": float(y_it),
                }
            )
    df_did = pd.DataFrame(rows)
    res_did = staggered_did_att_gt(
        df_did,
        unit_col="unit_id",
        time_col="period",
        cohort_col="cohort_g",
        outcome_col="outcome_y",
        covariate_cols=["baseline_x1"],
        cluster_col="cluster_id",
        control_group="not_yet_treated",
    )
    assert res_did["pretrend_test"]["parallel_trends_supported"] is True
    es_by_e = {row["event_time"]: row for row in res_did["event_study"]}
    assert abs(es_by_e[0]["att"] - 1.5) < 0.20
    assert abs(es_by_e[1]["att"] - 2.0) < 0.22
    assert res_did["overall_att"]["ci_lower"] > 1.5

    # 2. Local Linear Sharp & Fuzzy RD (`rd_local_linear_battery`)
    n_rd = 3000
    r_run = rng.uniform(-1.0, 1.0, n_rd)
    cov_pre = 0.5 * r_run + rng.normal(0.0, 0.5, n_rd)  # continuous at cutoff 0.0!
    z_cut = (r_run >= 0.0).astype(float)
    y_sharp = 1.0 + 0.8 * z_cut + 0.6 * r_run - 0.25 * (r_run**2) + rng.normal(0.0, 0.3, n_rd)
    df_rd = pd.DataFrame({"r": r_run, "y": y_sharp, "x_pre": cov_pre})
    res_sharp = rd_local_linear_battery(
        df_rd,
        running_col="r",
        outcome_col="y",
        cutoff=0.0,
        covariate_cols=["x_pre"],
    )
    assert res_sharp["design"] == "sharp"
    assert abs(res_sharp["conventional"]["estimate"] - 0.80) < 0.12
    assert abs(res_sharp["bias_corrected_robust"]["estimate"] - 0.80) < 0.15
    assert res_sharp["density_manipulation_test"]["manipulation_detected"] is False
    assert res_sharp["covariate_continuity_placebos"][0]["continuous_at_cutoff"] is True

    # Fuzzy RD with compliance jump = 0.60 and true LATE = 1.25
    p_treat = np.clip(0.15 + 0.60 * z_cut + 0.05 * r_run, 0.02, 0.98)
    d_fuzzy = rng.binomial(1, p_treat, n_rd).astype(float)
    y_fuzzy = 0.5 + 1.25 * d_fuzzy + 0.4 * r_run + rng.normal(0.0, 0.25, n_rd)
    df_frd = pd.DataFrame({"r": r_run, "d": d_fuzzy, "y": y_fuzzy})
    res_fuzzy = rd_local_linear_battery(df_frd, running_col="r", outcome_col="y", treatment_col="d", cutoff=0.0)
    assert res_fuzzy["design"] == "fuzzy"
    assert abs(res_fuzzy["conventional"]["estimate"] - 1.25) < 0.25
    assert (res_fuzzy["conventional"]["first_stage_f"] or 0.0) > 40.0

    # 3. Instrumental Variables / 2SLS (`iv_2sls_battery`): true LATE = 0.35, unobserved confounder biases OLS -> ~0.85
    n_iv = 2500
    cl_iv = np.arange(n_iv) // 25
    z_inst = rng.binomial(1, 0.5, n_iv).astype(float)
    w_cov = rng.normal(0.0, 1.0, n_iv)
    u_conf = rng.normal(0.0, 1.0, n_iv)
    d_endog = 0.75 * z_inst + 0.3 * w_cov + 0.8 * u_conf + rng.normal(0.0, 0.5, n_iv)
    y_iv = 1.0 + 0.35 * d_endog + 0.2 * w_cov + 0.7 * u_conf + rng.normal(0.0, 0.4, n_iv)
    df_iv = pd.DataFrame({"y": y_iv, "d": d_endog, "z": z_inst, "w": w_cov, "cl": cl_iv})
    res_iv = iv_2sls_battery(
        df_iv,
        outcome_col="y",
        treatment_col="d",
        instrument_cols="z",
        covariate_cols=["w"],
        cluster_col="cl",
    )
    assert abs(res_iv["late_2sls"]["estimate"] - 0.35) < 0.12
    assert res_iv["first_stage"]["effective_f"] > 50.0
    assert res_iv["first_stage"]["weak_instrument_f_lt_10"] is False
    ar_block = res_iv["anderson_rubin_weak_iv_robust"]
    assert ar_block["ci_lower"] <= 0.35 <= ar_block["ci_upper"]
    assert res_iv["ols_comparison_and_endogeneity"]["endogeneity_detected"] is True
    assert res_iv["ols_comparison_and_endogeneity"]["ols_estimate"] > 0.60
