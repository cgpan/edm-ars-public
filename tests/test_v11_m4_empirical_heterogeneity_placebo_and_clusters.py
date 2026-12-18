"""QMARS v11.0.0 Milestone M4 Tests: HSLS:09 School Pseudo-Cluster Fingerprint Reconstruction,
M=20 Chained MICE + Trimming Bounds, and Table 3 Subgroup Heterogeneity + Placebo Falsification (`$0.00`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from qmars.venue_loop import (
    ensure_empirical_sensitivity_appendix,
    ensure_empirical_table3_heterogeneity_placebo,
)
from src.empirical_causal_designs import (
    execute_declared_empirical_sensitivities,
    execute_empirical_heterogeneity_and_placebo_suite,
    reconstruct_pseudo_school_clusters,
)
from src.numbers import inventory


def test_m4_hsls09_school_fingerprint_cluster_reconstruction() -> None:
    rng = np.random.default_rng(20261218)
    n_schools = 85
    rows = []
    for s_idx in range(n_schools):
        cli = round(float(rng.normal(0.0, 1.0)), 3)
        tea = round(float(rng.normal(0.0, 1.0)), 3)
        cou = round(float(rng.normal(0.0, 1.0)), 3)
        pri = round(float(rng.normal(0.0, 1.0)), 3)
        ctrl = int(s_idx % 2) + 1
        loc = int(s_idx % 4) + 1
        reg = int(s_idx % 4) + 1
        n_stu = int(rng.integers(12, 26))
        for _i in range(n_stu):
            rows.append(
                {
                    "X1SCHOOLCLI": cli,
                    "X1COUPERTEA": tea,
                    "X1COUPERCOU": cou,
                    "X1COUPERPRI": pri,
                    "X1CONTROL": ctrl,
                    "X1LOCALE": loc,
                    "X1REGION": reg,
                    "X1TXMTSCOR": float(rng.normal(50.0, 10.0)),
                }
            )
    df_raw = pd.DataFrame(rows)
    df_out, cl_col, diag = reconstruct_pseudo_school_clusters(df_raw, min_valid_clusters=50)
    assert cl_col == "pseudo_school_id"
    assert diag["status"] == "success"
    assert diag["n_clusters"] == n_schools
    assert diag["singleton_fraction"] == 0.0
    assert cl_col in df_out.columns


def test_m4_m20_mice_trim_bounds_and_table3_heterogeneity_placebo_w3c_prov(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261219)
    n = 480
    schools = np.array([f"S_{i % 60:03d}" for i in range(n)])
    female = rng.binomial(1, 0.5, size=n).astype(float)
    parent_college = rng.binomial(1, 0.4, size=n).astype(float)
    # Pre-exposure baseline reading score orthogonal to treatment conditional on parent_college & female!
    prior_reading = 50.0 + 4.0 * parent_college + 1.5 * female + rng.normal(0.0, 6.0, size=n)
    p_treat = 1.0 / (1.0 + np.exp(-(-0.3 + 0.6 * parent_college + 0.2 * female)))
    treat = rng.binomial(1, p_treat, size=n).astype(float)
    # Heterogeneous effect: +4.0 for parent_college==0, +1.0 for parent_college==1 (strong moderation!)
    tau_i = 4.0 - 3.0 * parent_college
    y = 55.0 + tau_i * treat + 0.5 * prior_reading + 3.0 * parent_college + rng.normal(0.0, 4.5, size=n)

    prior_with_miss = prior_reading.copy()
    prior_with_miss[rng.random(n) < 0.12] = np.nan
    df = pd.DataFrame(
        {
            "math_post": y,
            "dual_enroll": treat,
            "female": female,
            "parent_college": parent_college,
            "prior_reading": prior_with_miss,
            "school_id": schools,
        }
    )

    sens = execute_declared_empirical_sensitivities(
        df,
        outcome_col="math_post",
        treatment_col="dual_enroll",
        covariate_cols=("female", "parent_college", "prior_reading"),
        cluster_col="school_id",
        m_imputations=20,
        seed=2026,
        output_path=tmp_path / "sensitivity_results.json",
    )
    assert sens["multiple_imputation_rubin"]["m_imputations"] == 20
    assert sens["overlap_trimmed_aipw"]["trim_lower"] in (0.02, 0.10)
    assert sens["overlap_trimmed_aipw"]["trim_upper"] in (0.90, 0.98)

    hp = execute_empirical_heterogeneity_and_placebo_suite(
        df,
        outcome_col="math_post",
        treatment_col="dual_enroll",
        covariate_cols=("female", "parent_college", "prior_reading"),
        moderator_cols=("parent_college", "female"),
        placebo_outcome_col="prior_reading",
        cluster_col="school_id",
        variable_labels={
            "parent_college": "Parent holds bachelor's degree",
            "female": "Female student",
            "prior_reading": "Baseline Grade 8 reading score",
        },
        output_path=tmp_path / "heterogeneity_placebo_results.json",
    )
    assert hp["n_moderators_tested"] == 2
    pc_sg = next(s for s in hp["subgroups"] if s["moderator"] == "parent_college")
    # True difference is -3.0 (1.0 vs 4.0) -> significant heterogeneity p & BH-FDR q!
    assert pc_sg["difference"] < -1.0
    assert pc_sg["q_fdr_bh"] < 0.05
    # Placebo baseline reading is pre-treatment orthogonal -> passes falsification!
    assert hp["placebo_falsification"]["executed"]
    assert hp["placebo_falsification"]["passed_falsification"]

    # Wire Appendix Table A1 (M=20 + explicit trim bounds) AND Table 3 into a bundle and verify W3C PROV lineage!
    res_obj = {"v10_sensitivity_battery": sens}
    (tmp_path / "results.json").write_text(json.dumps(res_obj, indent=2) + "\n", encoding="utf-8")
    macro_lines = [
        f"\\defineval{{{e.key}}}{{{e.rendered}}}"
        for e in inventory(res_obj, {}, max_macros=2000)
    ]
    (tmp_path / "numbers.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\begin{document}\n\\section{Results}\nPrimary analysis.\n\\end{document}\n",
        encoding="utf-8",
    )

    assert ensure_empirical_sensitivity_appendix(tmp_path, compile_pdf=False)
    assert ensure_empirical_table3_heterogeneity_placebo(tmp_path, compile_pdf=False)

    tab_a1 = (tmp_path / "tables" / "cau_tab_a1_sensitivity.tex").read_text(encoding="utf-8")
    tab_3 = (tmp_path / "tables" / "cau_tab3_heterogeneity_placebo.tex").read_text(encoding="utf-8")
    assert "results.v10_sensitivity_battery.multiple_imputation_rubin.m_imputations" in tab_a1
    assert "results.v10_sensitivity_battery.overlap_trimmed_aipw.trim_lower" in tab_a1
    assert "Panel A: Pre-Specified Baseline Subgroup Moderation Contrasts" in tab_3
    assert "Panel B: Pre-Exposure Baseline Negative-Control Placebo Falsification" in tab_3

    emit_provenance_bundle(tmp_path, track="empirical")
    vb = verify_pipeline_bundle(tmp_path)
    assert vb["verified"], vb["errors"]
    assert vb["n_macros_verified"] >= 25
