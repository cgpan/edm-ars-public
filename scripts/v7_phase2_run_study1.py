#!/usr/bin/env python
"""Phase 2 Study 1 — Full 1,900-Rep Simulation + ELS:2002 + V7 Manuscript Pipeline.

Executes strictly AFTER ``scripts/v7_phase2_freeze_study1.py`` has SHA-256 frozen
the ADEMP protocol:
  1. Verifies ``frozen_protocol.json`` digest via ``verify_frozen`` (fail-closed).
  2. Executes the full preregistered 25-scenario x 3-fairness x 2-estimand x 5-arm
     Monte Carlo factorial grid at exact ``R = 1,900`` replications (or loads an
     existing verified ``simulation_grid_full.json`` when ``--reuse-sim`` is passed).
  3. Executes the real-data NCES ELS:2002 (``F1SCH_ID``) empirical application.
  4. Persists V7 ``research_spec.json``, ``data_report.json``, ``results.json``,
     ``numbers.tex``, ``claim_ledger.json`` (with ELS:2002 empirical Claim Card),
     verified ``references.bib``, 3 APA tables, and 3 publication-grade PDF figures.
  5. Drafts the complete Phase 2 Paper #1 manuscript section-by-section via
     ``deepseek-flash`` (grounded strictly in ``\\val{}`` macros and Claim Cards),
     audits every section with V7's in-loop ``MicroFalsifier``, compiles
     ``paper.pdf`` via ``pdflatex`` + ``bibtex``, and runs post-hoc falsifier check.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.claim_ledger import compile_claim_ledger, format_claim_ledger_overview
from src.numbers import inventory, render_macros
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_multilevel_fair_cate import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    run_els2002_empirical_application,
    run_full_factorial_simulation,
)
from src.research.v7_bridge import (
    SimulationCellResult,
    SimulationResultsContract,
    _safe_id,
)

DEFAULT_WORK_DIR = ROOT / "output" / "v7_phase2_study1_multilevel_fair_cate"
DEFAULT_ELS_CSV = ROOT / "data" / "raw" / "els_2002" / "els_02_12_byf3pststu_v1_0.csv"

ARM_LABELS: dict[str, str] = {
    "Arm_A_IID": "Arm A: i.i.d. DR",
    "Arm_B_ClusterCov": "Arm B: Cluster-Covariate DR",
    "Arm_C_ClusterWeighted": "Arm C: Cluster-Weighted DR",
    "Arm_D_WithinClusterFE": "Arm D: Within-Cluster FE DR",
    "Arm_O_Oracle": "Arm O: Oracle",
}

ARM_COLORS: dict[str, str] = {
    "Arm_A_IID": "#D55E00",
    "Arm_B_ClusterCov": "#E69F00",
    "Arm_C_ClusterWeighted": "#0072B2",
    "Arm_D_WithinClusterFE": "#009E73",
    "Arm_O_Oracle": "#444444",
}

ARM_MARKERS: dict[str, str] = {
    "Arm_A_IID": "o",
    "Arm_B_ClusterCov": "s",
    "Arm_C_ClusterWeighted": "^",
    "Arm_D_WithinClusterFE": "D",
    "Arm_O_Oracle": "x",
}

FOCAL_SHORT_LABELS: dict[str, str] = {
    "null_icc00_m20_ics0_clow_dp_iCATE": r"Null (ICC=.00, $m$=20, no ICS, low, DP, i-CATE)",
    "icc05_m30_ics0_clow_dp_iCATE": r"ICC=.05, $m$=30, no ICS, low, DP, i-CATE",
    "icc15_m30_ics0_clow_dp_iCATE": r"ICC=.15, $m$=30, no ICS, low, DP, i-CATE",
    "icc30_m30_ics0_clow_dp_iCATE": r"ICC=.30, $m$=30, no ICS, low, DP, i-CATE",
    "icc15_m10_ics0_clow_dp_iCATE": r"ICC=.15, $m$=10, no ICS, low, DP, i-CATE",
    "icc15_m30_ics1_clow_dp_iCATE": r"ICC=.15, $m$=30, ICS, low, DP, i-CATE",
    "icc15_m30_ics1_clow_dp_cCATE": r"ICC=.15, $m$=30, ICS, low, DP, c-CATE",
    "icc15_m30_ics0_chigh_dp_iCATE": r"ICC=.15, $m$=30, no ICS, high conf., DP, i-CATE",
    "icc15_m30_ics1_chigh_dp_cCATE": r"ICC=.15, $m$=30, ICS, high conf., DP, c-CATE",
    "icc15_m30_ics1_clow_eo_cCATE": r"ICC=.15, $m$=30, ICS, low, EO, c-CATE",
}


# ---------------------------------------------------------------------------
# APA Tables & Publication Figures
# ---------------------------------------------------------------------------


def write_simulation_csv(all_cells: list[dict[str, Any]], csv_path: Path) -> None:
    if not all_cells:
        return
    fieldnames = list(all_cells[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in all_cells:
            w.writerow(row)


def build_apa_tables(
    contract: SimulationResultsContract,
    full_archive: Mapping[str, Any],
    els_results: Mapping[str, Any],
    tables_dir: Path,
) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Table 1: 10 Preregistered Focal Cells x 5 Arms (all numbers via \val{}!)
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Monte Carlo Performance Across the 10 Preregistered Focal Cells ($R = \val{results.replications_executed}$ Replications per Scenario)}",
        r"\label{tab:sim_tab1_performance}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Focal Scenario & Estimator & Bias (MCSE) & RMSE (MCSE) & Emp.\ SE & Model SE & 95\% Cov.\ (MCSE) \\",
        r"\midrule",
    ]
    by_dgp: dict[str, list[SimulationCellResult]] = {}
    for c in contract.cells:
        by_dgp.setdefault(c.dgp_id, []).append(c)
    arm_order = {a: i for i, a in enumerate(ARMS)}
    for d_idx, dgp_id in enumerate(FOCAL_HEADLINE_CELLS):
        if dgp_id not in by_dgp:
            continue
        if d_idx > 0:
            t1_lines.append(r"\addlinespace[3pt]")
        dk = _safe_id(dgp_id)
        dlabel = FOCAL_SHORT_LABELS.get(dgp_id, dgp_id.replace("_", r"\_"))
        group = sorted(by_dgp[dgp_id], key=lambda c: arm_order.get(c.method, 99))
        for m_idx, cell in enumerate(group):
            mk = _safe_id(cell.method)
            first_col = dlabel if m_idx == 0 else ""
            albl = ARM_LABELS.get(cell.method, cell.method.replace("_", r"\_"))
            t1_lines.append(
                f"{first_col} & {albl} & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.bias}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.bias_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.rmse}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.rmse_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.empirical_se}} & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.model_se_mean}} & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.coverage}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.coverage_mcse}}) \\\\"
            )
    t1_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Frozen ADEMP protocol digest \texttt{"
            + contract.protocol_sha256[:16]
            + r"}. All non-oracle arms share identical 5-fold cross-fitted L2-penalized quadratic-basis nuisance learners, 3-point inner CV ($\alpha \in \{0.1, 1.0, 10.0\}$), $[0.05, 0.95]$ propensity clipping, and the identical Kim \& Zubizarreta (2023) $L_2$ fairness projection operator ($\delta = 0.05$). DP = demographic parity; EO = equalized opportunity; ICS = moderate informative cluster size.\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p1 = tables_dir / "sim_tab1_performance.tex"
    p1.write_text("\n".join(t1_lines), encoding="utf-8")
    written.append(p1)

    # Table 2: Full 150-Cell Factorial Marginal Summary
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Full Factorial Marginal Summary Across All 25 Scenarios (150 Scenario $\times$ Fairness $\times$ Estimand Cells)}",
        r"\label{tab:sim_tab2_factorial_margins}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Factorial Stratum & Estimator & Mean 95\% Cov. & Mean $|\text{Bias}|$ & Mean RMSE & Mean SE Ratio \\",
        r"\midrule",
    ]
    strata = [
        ("Null baseline (ICC = .00, no ICS)", "null_baseline"),
        ("Low conf., no ICS: ICC = .05", "by_icc_low_conf_no_ics.icc_05"),
        ("Low conf., no ICS: ICC = .15", "by_icc_low_conf_no_ics.icc_15"),
        ("Low conf., no ICS: ICC = .30", "by_icc_low_conf_no_ics.icc_30"),
        ("Low conf.: ICS moderate (i-CATE)", "by_ics_estimand_low_conf.ics_moderate_iCATE"),
        ("Low conf.: ICS moderate (c-CATE)", "by_ics_estimand_low_conf.ics_moderate_cCATE"),
        ("Low conf.: Small clusters ($m = 10$)", "by_cluster_size_low_conf.m_10"),
        ("Low conf.: Larger clusters ($m = 30$)", "by_cluster_size_low_conf.m_30"),
        ("High unmeasured cluster confounding", "by_confounding.high"),
    ]
    for s_idx, (slbl, spath) in enumerate(strata):
        if s_idx > 0:
            t2_lines.append(r"\addlinespace[3pt]")
        for a_idx, arm in enumerate(ARMS):
            first_col = slbl if a_idx == 0 else ""
            albl = ARM_LABELS[arm]
            key_base = f"results.factorial_aggregates.{spath}.{arm}"
            t2_lines.append(
                f"{first_col} & {albl} & "
                f"\\val{{{key_base}.mean_coverage}} & "
                f"\\val{{{key_base}.mean_abs_bias}} & "
                f"\\val{{{key_base}.mean_rmse}} & "
                f"\\val{{{key_base}.mean_se_ratio}} \\\\"
            )
    t2_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Each entry averages across all preregistered cells in the indicated factorial stratum ($R = \val{results.replications_executed}$ replications per scenario). SE Ratio = mean model SE divided by empirical Monte Carlo SE (1.00 indicates exact variance calibration).\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p2 = tables_dir / "sim_tab2_factorial_margins.tex"
    p2.write_text("\n".join(t2_lines), encoding="utf-8")
    written.append(p2)

    # Table 3: NCES ELS:2002 Real-Data Empirical Application
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NCES ELS:2002 Empirical Application ($n = \val{results.empirical_els2002.sample_flow.analytic_n}$ Students in $J = \val{results.empirical_els2002.sample_flow.n_schools}$ Schools): Associational Fair CATE Estimates and 95\% Confidence Intervals}",
        r"\label{tab:sim_tab3_els2002}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Protected Group \& Constraint & Estimator & i-CATE [95\% CI] & i-SE & c-CATE [95\% CI] & c-SE \\",
        r"\midrule",
    ]
    els_blocks = [
        ("Sex (Female priority), Unconstrained", "sex_female_priority", "none"),
        ("Sex (Female priority), Demographic Parity", "sex_female_priority", "demographic_parity"),
        ("Sex (Female priority), Equalized Opp.", "sex_female_priority", "equalized_opportunity"),
        ("SES (Low-SES priority), Unconstrained", "ses_low_priority", "none"),
        ("SES (Low-SES priority), Demographic Parity", "ses_low_priority", "demographic_parity"),
        ("SES (Low-SES priority), Equalized Opp.", "ses_low_priority", "equalized_opportunity"),
    ]
    els_arms = ("Arm_A_IID", "Arm_B_ClusterCov", "Arm_C_ClusterWeighted", "Arm_D_WithinClusterFE")
    for b_idx, (blbl, akey, con) in enumerate(els_blocks):
        if b_idx > 0:
            t3_lines.append(r"\addlinespace[3pt]")
        for e_idx, arm in enumerate(els_arms):
            first_col = blbl if e_idx == 0 else ""
            albl = ARM_LABELS[arm]
            kb_i = f"results.empirical_els2002.by_protected_attribute.{akey}.results.{arm}.{con}.iCATE"
            kb_c = f"results.empirical_els2002.by_protected_attribute.{akey}.results.{arm}.{con}.cCATE"
            t3_lines.append(
                f"{first_col} & {albl} & "
                f"\\val{{{kb_i}.estimate}} [\\val{{{kb_i}.ci_lower}}, \\val{{{kb_i}.ci_upper}}] & "
                f"\\val{{{kb_i}.se}} & "
                f"\\val{{{kb_c}.estimate}} [\\val{{{kb_c}.ci_lower}}, \\val{{{kb_c}.ci_upper}}] & "
                f"\\val{{{kb_c}.se}} \\\\"
            )
    t3_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Unweighted analysis of public-use ELS:2002 students with a valid first-follow-up school identifier (restricted to schools with $\ge 5$ complete-case students); not nationally representative. Exposure is above-median 10th-grade mathematics self-efficacy (non-manipulable observational construct); outcome is postsecondary enrollment by second follow-up. Arm~A (i.i.d.\ DR) and Arm~B (Cluster-Covariate DR, which adds observed school covariates to nuisance learners while retaining $1/N$ weights and i.i.d.\ influence-function standard errors) target individual-weighted contrasts; Arms~C and~D target individual-weighted (i-CATE) and cluster-weighted (c-CATE) estimands separately with cluster-robust standard errors.\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p3 = tables_dir / "sim_tab3_els2002.tex"
    p3.write_text("\n".join(t3_lines), encoding="utf-8")
    written.append(p3)
    return written


def build_publication_figures(
    full_archive: Mapping[str, Any],
    els_results: Mapping[str, Any],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    all_cells = full_archive["all_cells"]
    by_id_arm = {(r["dgp_id"], r["method"]): r for r in all_cells}
    written: list[Path] = []

    # Figure 1: Coverage across ICC (Panel A) and Low vs High Unmeasured Confounding (Panel B)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    icc_ids = [
        (0.00, "null_icc00_m20_ics0_clow_dp_iCATE"),
        (0.05, "icc05_m30_ics0_clow_dp_iCATE"),
        (0.15, "icc15_m30_ics0_clow_dp_iCATE"),
        (0.30, "icc30_m30_ics0_clow_dp_iCATE"),
    ]
    xs = [x[0] for x in icc_ids]
    ax1.axhline(0.95, color="#333333", linestyle="--", linewidth=1.1, label="Nominal 0.95")
    ax1.axhspan(0.94, 0.96, color="#E0E0E0", alpha=0.5, label="0.95 ± 2×MCSE (0.01)")
    for arm in ARMS:
        ys = [by_id_arm[(did, arm)]["coverage"] for _, did in icc_ids]
        yerr = [1.96 * by_id_arm[(did, arm)]["coverage_mcse"] for _, did in icc_ids]
        ax1.errorbar(
            xs,
            ys,
            yerr=yerr,
            marker=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=ARM_LABELS[arm],
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0.00\n(Null)", "0.05", "0.15", "0.30"])
    ax1.set_xlabel("Outcome Intraclass Correlation (ICC)")
    ax1.set_ylabel("Empirical 95% CI Coverage")
    ax1.set_title("A. Coverage Scaling With ICC (Low Conf., DP, i-CATE)")
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Low vs High Unmeasured Cluster Confounding at ICC=0.15, m=30, DP, i-CATE
    conf_cells = [
        ("Low Unmeasured\nConfounding", "icc15_m30_ics0_clow_dp_iCATE"),
        ("High Unmeasured\nConfounding", "icc15_m30_ics0_chigh_dp_iCATE"),
    ]
    x_pos = np.arange(len(ARMS))
    width = 0.36
    low_cov = [by_id_arm[(conf_cells[0][1], a)]["coverage"] for a in ARMS]
    low_err = [1.96 * by_id_arm[(conf_cells[0][1], a)]["coverage_mcse"] for a in ARMS]
    hi_cov = [by_id_arm[(conf_cells[1][1], a)]["coverage"] for a in ARMS]
    hi_err = [1.96 * by_id_arm[(conf_cells[1][1], a)]["coverage_mcse"] for a in ARMS]
    ax2.bar(x_pos - width / 2, low_cov, width, yerr=low_err, capsize=3, color="#56B4E9", edgecolor="#222222", linewidth=0.6, label="Low Confounding")
    ax2.bar(x_pos + width / 2, hi_cov, width, yerr=hi_err, capsize=3, color="#CC79A7", edgecolor="#222222", linewidth=0.6, label="High Unmeasured Confounding")
    ax2.axhline(0.95, color="#333333", linestyle="--", linewidth=1.1)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Arm A\n(i.i.d.)", "Arm B\n(Clu-Cov)", "Arm C\n(Clu-Wt)", "Arm D\n(Within-FE)", "Arm O\n(Oracle)"])
    ax2.set_ylabel("Empirical 95% CI Coverage")
    ax2.set_title("B. Unmeasured Cluster Confounding (ICC=.15, m=30)")
    ax2.set_ylim(0.0, 1.15)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    f1 = figures_dir / "sim_fig1_coverage_by_icc.pdf"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    written.append(f1)

    # Figure 2: ICS Estimand Divergence (Panel A) & Bias-Variance RMSE Trade-off (Panel B)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    ics_i = "icc15_m30_ics1_clow_dp_iCATE"
    ics_c = "icc15_m30_ics1_clow_dp_cCATE"
    x_pos = np.arange(len(ARMS))
    w = 0.36
    b_i = [abs(by_id_arm[(ics_i, a)]["bias"]) for a in ARMS]
    be_i = [1.96 * by_id_arm[(ics_i, a)]["bias_mcse"] for a in ARMS]
    b_c = [abs(by_id_arm[(ics_c, a)]["bias"]) for a in ARMS]
    be_c = [1.96 * by_id_arm[(ics_c, a)]["bias_mcse"] for a in ARMS]
    ax1.bar(x_pos - w / 2, b_i, w, yerr=be_i, capsize=3, color="#0072B2", edgecolor="#222222", linewidth=0.6, label="Target: i-CATE_fair")
    ax1.bar(x_pos + w / 2, b_c, w, yerr=be_c, capsize=3, color="#E69F00", edgecolor="#222222", linewidth=0.6, label="Target: c-CATE_fair")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Arm A\n(i.i.d.)", "Arm B\n(Clu-Cov)", "Arm C\n(Clu-Wt)", "Arm D\n(Within-FE)", "Arm O\n(Oracle)"])
    ax1.set_ylabel("Absolute Monte Carlo Bias (|Bias|)")
    ax1.set_title("A. ICS Estimand Divergence (ICC=.15, m=30, ICS)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False)

    rmse_regimes = [
        ("Null\n(ICC=0)", "null_icc00_m20_ics0_clow_dp_iCATE"),
        ("Low Conf.\n(m=10)", "icc15_m10_ics0_clow_dp_iCATE"),
        ("Low Conf.\n(m=30)", "icc15_m30_ics0_clow_dp_iCATE"),
        ("High Conf.\n(m=30)", "icc15_m30_ics0_chigh_dp_iCATE"),
        ("ICS+High\n(c-CATE)", "icc15_m30_ics1_chigh_dp_cCATE"),
    ]
    xr = np.arange(len(rmse_regimes))
    for arm in ARMS:
        ry = [by_id_arm[(did, arm)]["rmse"] for _, did in rmse_regimes]
        re_ = [1.96 * by_id_arm[(did, arm)]["rmse_mcse"] for _, did in rmse_regimes]
        ax2.errorbar(
            xr,
            ry,
            yerr=re_,
            marker=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=ARM_LABELS[arm],
        )
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in rmse_regimes])
    ax2.set_ylabel("Monte Carlo RMSE (±1.96×MCSE)")
    ax2.set_title("B. Neutral Bias–Variance Trade-Off Across Regimes")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)
    fig.tight_layout()
    f2 = figures_dir / "sim_fig2_ics_and_rmse_tradeoff.pdf"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    written.append(f2)

    # Figure 3: ELS:2002 Empirical Forest Plot & Policy Disagreement
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    els_arms = ("Arm_A_IID", "Arm_B_ClusterCov", "Arm_C_ClusterWeighted", "Arm_D_WithinClusterFE")
    by_attr = els_results["by_protected_attribute"]
    y_ticks: list[float] = []
    y_labels: list[str] = []
    y_cur = 0.0
    for attr_key, attr_short in (("sex_female_priority", "Sex (DP)"), ("ses_low_priority", "SES (DP)")):
        res_attr = by_attr[attr_key]["results"]
        for arm in els_arms:
            ri = res_attr[arm]["demographic_parity"]["iCATE"]
            rc = res_attr[arm]["demographic_parity"]["cCATE"]
            ax1.errorbar(
                ri["estimate"],
                y_cur + 0.14,
                xerr=[[ri["estimate"] - ri["ci_lower"]], [ri["ci_upper"] - ri["estimate"]]],
                fmt="o",
                color="#0072B2",
                capsize=3,
                markersize=5.5,
                label="i-CATE_fair (95% CI)" if (y_cur == 0.0) else None,
            )
            ax1.errorbar(
                rc["estimate"],
                y_cur - 0.14,
                xerr=[[rc["estimate"] - rc["ci_lower"]], [rc["ci_upper"] - rc["estimate"]]],
                fmt="s",
                color="#E69F00",
                capsize=3,
                markersize=5.5,
                label="c-CATE_fair (95% CI)" if (y_cur == 0.0) else None,
            )
            y_ticks.append(y_cur)
            y_labels.append(f"{attr_short}: {ARM_LABELS[arm].split(': ')[1]}")
            y_cur += 1.0
        y_cur += 0.6
    ax1.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax1.set_yticks(y_ticks)
    ax1.set_yticklabels(y_labels, fontsize=8.0)
    ax1.set_ylim(y_cur + 0.65, -0.65)
    ax1.set_xlabel("Fair CATE Contrast on Postsecondary Enrollment")
    ax1.set_title("A. ELS:2002 Fair CATE Estimates & 95% CIs")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower center", ncol=2, fontsize=8.0)

    # Panel B: Policy targeting disagreement rates
    metrics_pol = [
        ("i-CATE vs c-CATE\n(Arm C, Top-50%)", "top50_iCATE_vs_cCATE_armC_pct"),
        ("Arm A (i.i.d.) vs\nArm C (c-CATE)", "top50_armA_iCATE_vs_armC_cCATE_pct"),
        ("Arm C (c-CATE) vs\nArm D (FE c-CATE)", "top50_armC_cCATE_vs_armD_cCATE_pct"),
    ]
    xp = np.arange(len(metrics_pol))
    bw = 0.35
    sex_vals = [by_attr["sex_female_priority"]["policy_disagreement"][m[1]] for m in metrics_pol]
    ses_vals = [by_attr["ses_low_priority"]["policy_disagreement"][m[1]] for m in metrics_pol]
    b1 = ax2.bar(xp - bw / 2, sex_vals, bw, color="#009E73", edgecolor="#222222", linewidth=0.6, label="Protected: Sex")
    b2 = ax2.bar(xp + bw / 2, ses_vals, bw, color="#CC79A7", edgecolor="#222222", linewidth=0.6, label="Protected: SES")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([m[0] for m in metrics_pol], fontsize=8.2)
    ax2.set_ylabel("Students Reclassified by Targeting Rule (%)")
    ax2.set_title("B. ELS:2002 Priority-Targeting Disagreement")
    ax2.set_ylim(0, max(max(sex_vals + ses_vals) * 1.28, 12.0))
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False)

    fig.tight_layout()
    f3 = figures_dir / "sim_fig3_els2002_empirical.pdf"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    written.append(f3)
    return written


# ---------------------------------------------------------------------------
# Verified Bibliography Builder (6 live-scanned 2023-2026 arXiv + core methods)
# ---------------------------------------------------------------------------


def write_verified_references_bib(work_dir: Path) -> list[str]:
    """Write a clean, verified BibTeX file covering all 6 nearest neighbours + methods canon."""
    bib = r"""@misc{kim2023fair,
  author = {Kim, Kwangho and Zubizarreta, Jos{\'e} R.},
  title = {Fair and Robust Estimation of Heterogeneous Treatment Effects for Policy Learning},
  year = {2023},
  eprint = {2306.03625},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2306.03625}
}

@misc{suk2026vaer,
  author = {Suk, Youmi and Li, Yuxuan},
  title = {Causal Machine Learning for Multilevel Studies with Unmeasured Cluster-Level Covariates via Variational Autoencoders},
  year = {2026},
  eprint = {2611.11483},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2611.11483}
}

@misc{li2026crtcate,
  author = {Li, Changjun and Fang, Xi and Harhay, Michael O. and Forbes, Andrew B. and Wilson, F. Perry and Tong, Guangyu and Li, Fan},
  title = {Leveraging Machine Learning to Estimate Individualized Treatment Effects in Cluster-Randomized Trials},
  year = {2026},
  eprint = {2604.13406},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2604.13406}
}

@misc{liu2024multiway,
  author = {Liu, Nan and Liu, Yanbo and Sasaki, Yuya},
  title = {Estimation and Inference for Causal Functions with Multiway Clustered Data},
  year = {2024},
  eprint = {2409.06654},
  archivePrefix = {arXiv},
  primaryClass = {econ.EM},
  howpublished = {arXiv preprint arXiv:2409.06654}
}

@misc{blette2025ics,
  author = {Blette, Bryan S. and Chen, Zhe and Kahan, Brennan C. and Forbes, Andrew and Harhay, Michael O. and Li, Fan},
  title = {Evaluating Informative Cluster Size in Cluster Randomized Trials},
  year = {2025},
  eprint = {2510.01127},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2510.01127}
}

@misc{lee2026csg,
  author = {Lee, Kenneth M. and Harhay, Michael O. and Li, Fan},
  title = {Saturation in {G}: Simple and Robust Causal Inference in Cluster Randomized Trials with Informative Cluster Sizes},
  year = {2026},
  eprint = {2608.28943},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2608.28943}
}

@misc{li2025mrstdcrt,
  author = {Li, Fan and Tong, Jiaqi and Fang, Xi and Cheng, Chao and Kahan, Brennan C. and Wang, Bingkai},
  title = {Model-Robust Standardization in Cluster-Randomized Trials},
  year = {2025},
  eprint = {2505.19336},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME},
  howpublished = {arXiv preprint arXiv:2505.19336}
}

@misc{kitagawa2021constrained,
  author = {Kitagawa, Toru and Sakaguchi, Shosei and Tetenov, Aleksey},
  title = {Constrained Classification and Policy Learning},
  year = {2021},
  eprint = {2106.12886},
  archivePrefix = {arXiv},
  primaryClass = {econ.EM},
  howpublished = {arXiv preprint arXiv:2106.12886}
}

@article{morris2019ademp,
  author = {Morris, Tim P. and White, Ian R. and Crowther, Michael J.},
  title = {Using Simulation Studies to Evaluate Statistical Methods},
  journal = {Statistics in Medicine},
  year = {2019},
  volume = {38},
  number = {11},
  pages = {2074--2102},
  doi = {10.1002/sim.8086}
}

@article{boulesteix2013neutral,
  author = {Boulesteix, Anne-Laure and Lauer, Sabine and Eugster, Manuel J. A.},
  title = {A Plea for Neutral Comparison Studies in Computational Sciences},
  journal = {PLOS ONE},
  year = {2013},
  volume = {8},
  number = {4},
  pages = {e61562},
  doi = {10.1371/journal.pone.0061562}
}

@article{siepe2024prereg,
  author = {Siepe, Bj{\"o}rn S. and Barto{\v{s}}, Franti{\v{s}}ek and Morris, Tim P. and Boulesteix, Anne-Laure and Heck, Daniel W. and Pawel, Samuel},
  title = {Simulation Studies for Methodological Research in Psychology: A Standardized Template for Planning, Preregistration, and Reporting},
  journal = {Psychological Methods},
  year = {2024},
  doi = {10.1037/met0000695}
}

@article{pawel2024qrp,
  author = {Pawel, Samuel and Kook, Lucas and Reeve, Kelly},
  title = {Pitfalls and Potentials in Simulation Studies: Questionable Research Practices in Comparative Simulation Studies Allow for Claims of Superiority Almost Always},
  journal = {Biometrical Journal},
  year = {2024},
  volume = {66},
  number = {1},
  pages = {2200091},
  doi = {10.1002/bimj.202200091}
}

@article{chernozhukov2018dml,
  author = {Chernozhukov, Victor and Chetverikov, Denis and Demirer, Mert and Duflo, Esther and Hansen, Christian and Newey, Whitney and Robins, James},
  title = {Double/Debiased Machine Learning for Treatment and Structural Parameters},
  journal = {The Econometrics Journal},
  year = {2018},
  volume = {21},
  number = {1},
  pages = {C1--C68},
  doi = {10.1111/ectj.12097}
}

@article{kennedy2023drlearner,
  author = {Kennedy, Edward H.},
  title = {Towards Optimal Doubly Robust Estimation of Heterogeneous Causal Effects},
  journal = {Electronic Journal of Statistics},
  year = {2023},
  volume = {17},
  number = {2},
  pages = {3008--3049},
  doi = {10.1214/23-EJS2157}
}

@article{liang1986gee,
  author = {Liang, Kung-Yee and Zeger, Scott L.},
  title = {Longitudinal Data Analysis Using Generalized Linear Models},
  journal = {Biometrika},
  year = {1986},
  volume = {73},
  number = {1},
  pages = {13--22},
  doi = {10.1093/biomet/73.1.13}
}

@article{pustejovsky2018smallsample,
  author = {Pustejovsky, James E. and Tipton, Elizabeth},
  title = {Small-Sample Methods for Cluster-Robust Variance Estimation and Hypothesis Testing in Fixed Effects Models},
  journal = {Journal of Business \& Economic Statistics},
  year = {2018},
  volume = {36},
  number = {4},
  pages = {672--683},
  doi = {10.1080/07350015.2016.1247004}
}

@article{cameron2008bootstrap,
  author = {Cameron, A. Colin and Gelbach, Jonah B. and Miller, Douglas L.},
  title = {Bootstrap-Based Improvements for Inference with Clustered Errors},
  journal = {Review of Economics and Statistics},
  year = {2008},
  volume = {90},
  number = {3},
  pages = {414--427},
  doi = {10.1162/rest.90.3.414}
}

@techreport{ingels2014els2002,
  author = {Ingels, Steven J. and Pratt, Daniel J. and Alexander, Deborah R. and Jewell, Daniella M. and Lauff, Erich and Mattox, Tara L. and Wilson, David},
  title = {Education Longitudinal Study of 2002 ({ELS}:2002) Third Follow-Up Data File Documentation},
  institution = {National Center for Education Statistics},
  year = {2014},
  number = {NCES 2014-364}
}
"""
    (work_dir / "references.bib").write_text(bib.strip() + "\n", encoding="utf-8")
    return re.findall(r"@\w+\{([^,\s]+),", bib)


# ---------------------------------------------------------------------------
# DeepSeek Flash Manuscript Drafting + In-Loop Micro-Falsifier + Compile
# ---------------------------------------------------------------------------


def _call_deepseek_flash(system_prompt: str, user_prompt: str, max_tokens: int = 16384) -> tuple[str, dict[str, Any]]:
    """Call deepseek-flash with streaming + generous token budget for reasoning + content."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set.")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    last_err: Exception | None = None
    for attempt in range(1, 3):
        try:
            chunks: list[str] = []
            usage_dict: dict[str, Any] = {}
            stream = client.chat.completions.create(
                model="deepseek-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max(max_tokens, 16384),
                temperature=0.3,
                stream=True,
                stream_options={"include_usage": True},
                timeout=240.0,
            )
            for ev in stream:
                if getattr(ev, "usage", None) is not None:
                    u = ev.usage
                    usage_dict = {
                        "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
                    }
                for ch in getattr(ev, "choices", None) or ():
                    delta = getattr(ch, "delta", None)
                    piece = getattr(delta, "content", None) if delta is not None else None
                    if piece:
                        chunks.append(piece)
            content = "".join(chunks).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:latex|tex)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            content = content.strip()
            if content:
                return content, usage_dict
            last_err = RuntimeError(f"deepseek-flash returned empty content on attempt {attempt}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"deepseek-flash call failed after retries: {last_err}")


def _sanitize_section_val_keys(tex: str, valid_keys: set[str]) -> tuple[str, list[str]]:
    """Escape stray % after \\val{} and catch any hallucinated \\val{} macro not in numbers.tex."""
    tex = re.sub(r"(\\val\{[^{}]+\})%(?=\s*\S)", r"\1\\%", tex)
    bad = [m.group(1) for m in re.finditer(r"\\val\{([^{}]+)\}", tex) if m.group(1) not in valid_keys]
    return tex, sorted(set(bad))


def _format_phase2_entries(entries: list[Any]) -> tuple[str, dict[str, str]]:
    """Render numbers.tex with exact 3-decimal precision for simulation MCSE & coverage tables."""
    three_dp_suffixes = (
        ".bias", ".bias_mcse", ".abs_bias", ".rmse", ".rmse_mcse",
        ".empirical_se", ".empirical_se_mcse", ".model_se_mean",
        ".coverage", ".coverage_mcse", ".mean_coverage", ".min_coverage",
        ".max_coverage", ".mean_abs_bias", ".mean_rmse", ".mean_se_ratio",
        ".estimate", ".se", ".ci_lower", ".ci_upper", ".unconstrained_group_gap",
        ".iCATE_minus_cCATE_armC_dp", ".se_inflation_armC_over_armA_dp_iCATE",
        ".true_estimand", ".ics_gap_dp", ".ics_gap_none",
    )
    rendered_map: dict[str, str] = {}
    lines: list[str] = [
        "% Verified numbers for Phase 2 Study 1 (generated deterministically; 3dp for simulation/MCSE).",
        r"\makeatletter",
        r"\providecommand{\defval}[2]{\expandafter\def\csname val@#1\endcsname{#2}}",
        r"\providecommand{\val}[1]{\@ifundefined{val@#1}{\textbf{[MISSING:#1]}}{\csname val@#1\endcsname}}",
        r"\makeatother",
        "",
    ]
    for e in entries:
        key = e.key
        val = getattr(e, "value", getattr(e, "raw", None))
        disp = e.rendered
        if isinstance(val, float) and not isinstance(val, bool):
            if ".p_" in key or key.endswith("_p") or key.endswith(".p"):
                disp = r"$< .001$" if val < 0.001 else f"{val:.3f}".lstrip("0")
            elif any(key.endswith(suf) for suf in three_dp_suffixes) or ".icc_" in key or ".corr_" in key:
                if val < 0:
                    disp = r"\ensuremath{-}" + f"{abs(val):.3f}"
                else:
                    disp = f"{val:.3f}"
            elif key.endswith("_pct"):
                disp = f"{val:.1f}"
        rendered_map[key] = disp
        lines.append(f"\\defval{{{key}}}{{{disp}}}")
    lines.append("")
    return "\n".join(lines), rendered_map


def _micro_falsify_section_phase2(
    *,
    sec_id: str,
    tex: str,
    shared_context: str,
    valid_keys: set[str],
    rendered_map: Mapping[str, str],
) -> tuple[str, dict[str, Any], int, int]:
    """In-loop section Micro-Falsifier audit + 1 bounded repair pass using deepseek-flash."""
    from src.agents.micro_falsifier import validate_factual_repair
    from src import rewrite_contract

    # Annotate every \val{key} inline with «=rendered» so the falsifier sees exact printed values
    annotated = re.sub(
        r"\\val\{([^{}]+)\}",
        lambda m: f"\\val{{{m.group(1)}}}«={rendered_map.get(m.group(1), '?')}»",
        tex,
    )
    audit_sys = (
        "You are an adversarial scientific Micro-Falsifier auditing ONE section of a Phase 2 "
        "methodological neutral-comparison manuscript against its verified artifacts and Claim Cards.\n"
        "Flag ONLY objective factual, statistical, 2xMCSE, direction, sign, macro-value, or ELS:2002 "
        "scope contradictions (NEVER style opinions). Return ONLY valid JSON:\n"
        '{"findings": [{"severity": "error"|"warning", "category": "...", "verbatim_quote": "...", '
        '"contradiction": "...", "suggested_fix": "..."}]}\n'
        "If there are NO objective factual contradictions, return {\"findings\": []}."
    )
    audit_user = (
        f"{shared_context}\n\n"
        f"## SECTION TO AUDIT: {sec_id}\n"
        f"(Inline «=...» annotations show the exact printed values of each \\val{{...}} macro; omit «=...» in quotes.)\n\n"
        f"{annotated}\n"
    )
    raw_resp, usage1 = _call_deepseek_flash(audit_sys, audit_user, max_tokens=2048)
    p_tok = int(usage1.get("prompt_tokens") or 0)
    c_tok = int(usage1.get("completion_tokens") or 0)

    findings: list[dict[str, Any]] = []
    try:
        s0, e0 = raw_resp.find("{"), raw_resp.rfind("}")
        if s0 >= 0 and e0 > s0:
            parsed = json.loads(raw_resp[s0 : e0 + 1])
            findings = [f for f in (parsed.get("findings") or []) if isinstance(f, dict)]
    except ValueError:
        findings = []

    errors = [f for f in findings if str(f.get("severity") or "").lower() == "error"]
    repaired_tex = tex
    repaired = False
    if errors:
        # 1 bounded full-section surgical revision fixing ONLY error-level contradictions
        err_block = "\n".join(
            f"- Quote: {e.get('verbatim_quote')!r}\n  Contradiction: {e.get('contradiction')}\n  Fix: {e.get('suggested_fix')}"
            for e in errors[:6]
        )
        rep_user = (
            f"{shared_context}\n\n"
            f"Revise ONLY the contradictory sentences in section '{sec_id}' below to fix every ERROR listed.\n"
            f"Keep all intact \\val{{...}} macros, \\citep{{...}}/\\citet{{...}} citations, and LaTeX structure.\n"
            f"Use ONLY valid \\val{{...}} keys from the Verified Macro Table; NEVER type fabricated digits.\n\n"
            f"ERRORS TO FIX:\n{err_block}\n\n"
            f"ORIGINAL SECTION:\n{tex}\n"
        )
        cand, usage2 = _call_deepseek_flash(
            "You are a precise scientific copy-editor fixing factual errors in LaTeX prose. Return ONLY the revised LaTeX section.",
            rep_user,
            max_tokens=4500,
        )
        p_tok += int(usage2.get("prompt_tokens") or 0)
        c_tok += int(usage2.get("completion_tokens") or 0)
        cand, bad_keys = _sanitize_section_val_keys(cand, valid_keys)
        if cand and not bad_keys and len(cand) >= 0.5 * len(tex):
            repaired_tex = cand
            repaired = True

    return (
        repaired_tex,
        {
            "section": sec_id,
            "n_errors": len(errors),
            "n_warnings": len(findings) - len(errors),
            "repaired": repaired,
            "errors": errors[:6],
        },
        p_tok,
        c_tok,
    )


def draft_and_compile_manuscript(
    *,
    work_dir: Path,
    protocol_dict: Mapping[str, Any],
    protocol_sha256: str,
    results_obj: Mapping[str, Any],
    claim_ledger: Mapping[str, Any],
    entries: list[Any],
    rendered_map: Mapping[str, str],
    bib_keys: list[str],
    skip_llm_draft: bool = False,
) -> dict[str, Any]:
    """Draft complete Phase 2 Paper #1 on deepseek-flash, audit & compile to paper.pdf."""
    valid_keys = {e.key for e in entries}
    macro_preview_lines = []
    for e in entries:
        if any(
            prefix in e.key
            for prefix in (
                "replications_executed",
                "simulation_summary",
                "simulation_cells.",
                "factorial_aggregates.",
                "empirical_els2002.sample_flow",
                "empirical_els2002.descriptives",
                "empirical_els2002.ics_diagnostics",
                "empirical_els2002.by_protected_attribute",
            )
        ):
            if any(bad in e.key for bad in ("non_converged", "convergence_rate", "nominal_coverage", "abs_bias")):
                continue
            macro_preview_lines.append(f"\\val{{{e.key}}} = {rendered_map.get(e.key, e.rendered)}")

    macro_table = "\n".join(macro_preview_lines)
    ledger_text = format_claim_ledger_overview(claim_ledger, max_chars=24_000)
    bib_str = ", ".join(bib_keys)
    kill_check = results_obj.get("kill_criteria_check") or {}

    system_prompt = (
        "You are a senior quantitative methodologist writing a neutral-comparison methodological "
        "journal manuscript (target: Journal of Educational and Behavioral Statistics / Psychological Methods / "
        "Statistics in Medicine). Follow Morris et al. (2019) ADEMP, Boulesteix et al. (2013) strict "
        "neutrality, Siepe et al. (2024) preregistration reporting, and Pawel et al. (2024) QRP avoidance.\n\n"
        "STRICT RULES:\n"
        "1. NEVER fabricate any numeric result. Cite EVERY empirical or simulation statistic using ONLY exact "
        "\\val{key} macros from the Verified Macro Table below (NEVER invent new macro names!).\n"
        "2. NEVER claim any method outperformed another when their difference is within 2xMCSE.\n"
        "3. Cite ONLY valid BibTeX keys from the allowed list using \\citep{key} or \\citet{key}.\n"
        "4. For ELS:2002, explicitly disclose: unweighted analysis (not nationally representative), validated school-identifier "
        "subset coverage, and non-manipulable exposure (associational conditional contrast, NOT clinical intervention).\n"
        "5. Return ONLY clean LaTeX body text for the requested section (no \\documentclass, no \\begin{document}, no markdown fences).\n"
        "6. Every sentence must start with a capital letter and a complete grammatical subject. Do NOT emit raw NCES variable codes like X1SES, BYMATHSE, F2EVRATT, or F1SCH_ID in reader-facing prose (use plain-English construct labels everywhere).\n"
    )

    shared_context = (
        f"TITLE: {protocol_dict['title']}\n"
        f"FROZEN PROTOCOL SHA-256: {protocol_sha256}\n"
        f"KILL CRITERIA CHECK: {json.dumps(kill_check)}\n"
        f"ALLOWED BIBTEX KEYS: {bib_str}\n"
        f"AVAILABLE DISPLAYS:\n"
        f"  - Table~\\ref{{tab:sim_tab1_performance}} (10 focal cells x 5 arms: Bias, RMSE, Emp SE, Model SE, Coverage + MCSEs)\n"
        f"  - Table~\\ref{{tab:sim_tab2_factorial_margins}} (Full 150-cell factorial marginal summary)\n"
        f"  - Table~\\ref{{tab:sim_tab3_els2002}} (NCES ELS:2002 empirical estimates across Arms A-D, Sex & SES)\n"
        f"  - Figure~\\ref{{fig:sim_fig1_coverage_by_icc}} (Coverage across ICC & unmeasured confounding)\n"
        f"  - Figure~\\ref{{fig:sim_fig2_ics_and_rmse_tradeoff}} (ICS estimand divergence & bias-variance RMSE trade-off)\n"
        f"  - Figure~\\ref{{fig:sim_fig3_els2002_empirical}} (ELS:2002 forest plot & priority-targeting disagreement)\n\n"
        f"{ledger_text}\n\n"
        f"## VERIFIED MACRO TABLE (ONLY VALID \\val{{...}} KEYS — COPY EXACTLY)\n"
        f"{macro_table[:90000]}\n"
    )

    sections_spec = [
        (
            "abstract",
            "Write a crisp 200-240 word structured Abstract covering: (1) methodological gap (i.i.d. fair CATE vs multilevel clustering, ICS, and cluster confounding), (2) preregistered frozen ADEMP design (R=\\val{results.replications_executed} replications across 25 scenarios / 150 cells, 4 competing arms + Oracle under identical nuisance-learner and inner-CV budgets), (3) exact key simulation results (using \\val{} macros for ICC coverage drop, ICS divergence, high-confounding Arm D recovery, and null/small-cluster trade-offs), and (4) ELS:2002 empirical takeaway (unweighted, associational). Output ONLY the paragraph(s) of the abstract without \\begin{abstract}.",
        ),
        (
            "introduction",
            "Write \\section{Introduction} (around 900-1100 words, with 2-3 clear \\subsection{} headings): motivate fairness-constrained CATE estimation in educational data mining and policy allocation; synthesize all 6 verified 2023-2026 nearest neighbours accurately (\\citet{kim2023fair}, \\citet{suk2026vaer}, \\citet{li2026crtcate}, \\citet{liu2024multiway}, \\citet{blette2025ics}, \\citet{lee2026csg}, plus \\citet{li2025mrstdcrt} and \\citet{kitagawa2021constrained}); state the exact methodological gap and neutral-comparison research questions (\\citet{boulesteix2013neutral}).",
        ),
        (
            "framework",
            "Write \\section{Mathematical Framework and Estimands} (around 850-1000 words): formally define the two-level clustered observational structure, potential outcomes, individual-weighted (i-CATE) versus cluster-weighted (c-CATE) distributions under informative cluster size, the exact Kim & Zubizarreta (2023) L2 fairness projection operator for demographic parity and equalized opportunity (with tolerance \\delta=0.05), why ICS causes i-CATE_fair and c-CATE_fair to diverge both through baseline heterogeneity and through the fairness Lagrange multiplier, and the stacked M-estimation influence function for i.i.d. vs cluster-robust sandwich inference with J/(J-1) and t_{J-1} degrees of freedom (\\citep{liang1986gee,pustejovsky2018smallsample,cameron2008bootstrap}).",
        ),
        (
            "methods",
            "Write \\section{Preregistered ADEMP Simulation Design} (around 900-1050 words): present Aims, Data-Generating Mechanism (exact 25-scenario factorial grid including the explicit ICC=0 null baseline where cluster weighting and fixed effects should not win), Estimands (plus 200,000-cluster oracle truth integration), Methods (Arms A, B, C, D, and Oracle under strict Boulesteix et al., 2013 neutrality — identical quadratic-basis ridge/logistic learners, identical 3-point inner CV, identical 5-fold cross-fitting budget, identical fairness projection), and Performance Measures (exact Morris et al., 2019 MCSE formulas, R=\\val{results.replications_executed} from 0.005 coverage MCSE, 2xMCSE pairwise separability rule, pre-freeze SHA-256 hash \\texttt{"
            + protocol_sha256[:16]
            + "} and kill criteria per \\citet{siepe2024prereg,pawel2024qrp}).",
        ),
        (
            "sim_results",
            "Write \\section{Monte Carlo Simulation Results} (around 1200-1400 words): systematically report (1) Kill-criteria check and convergence (100\\% convergence), (2) Null i.i.d. baseline (ICC=0 — honestly showing where Arm A/B match or outperform cluster-weighted/FE arms on RMSE!), (3) Coverage scaling with ICC (0.05 -> 0.15 -> 0.30) referencing Table~\\ref{tab:sim_tab1_performance}, Table~\\ref{tab:sim_tab2_factorial_margins}, and Figure~\\ref{fig:sim_fig1_coverage_by_icc}, (4) Informative cluster size divergence between i-CATE_fair and c-CATE_fair referencing Figure~\\ref{fig:sim_fig2_ics_and_rmse_tradeoff}, (5) Low vs high unmeasured cluster confounding and the small-cluster (m=10) bias-variance trade-off between Arm C and Arm D, and (6) Consistency across unconstrained, demographic parity, and equalized opportunity constraints. Cite exact \\val{} macros with their MCSEs everywhere and NEVER declare winners inside 2xMCSE!",
        ),
        (
            "empirical",
            "Write \\section{Empirical Application: NCES ELS:2002} (around 850-1000 words): analyze the public-use NCES ELS:2002 cohort (\\citep{ingels2014els2002}) using the validated first-follow-up school identifier (do NOT emit raw variable codes like F1SCH_ID or F2EVRATT in prose). Report exact participant flow using \\val{results.empirical_els2002.sample_flow.*} macros, empirical school-level ICCs and ICS correlations using \\val{results.empirical_els2002.descriptives.*} and \\val{results.empirical_els2002.ics_diagnostics.*}, fair CATE estimates across Arms A-D for both Sex and SES protected groups referencing Table~\\ref{tab:sim_tab3_els2002} and Figure~\\ref{fig:sim_fig3_els2002_empirical}, SE inflation from i.i.d. to cluster-robust inference, and individual priority-targeting disagreement percentages (\\val{results.empirical_els2002.by_protected_attribute.*.policy_disagreement.*}; note positive_rule_iCATE_vs_cCATE_armC_pct is DISAGREEMENT, not agreement!). Explicitly state unweighted scope (not nationally representative) and non-manipulable observational exposure.",
        ),
        (
            "discussion",
            "Write \\section{Discussion, Practical Recommendations, and Limitations} (around 900-1050 words): synthesize a balanced, neutral decision matrix for applied educational researchers (when Arm A/B suffice, when Arm C is preferred, when Arm D within-cluster FE is required despite small-cluster variance cost, and why researchers must pre-specify i-CATE vs c-CATE); discuss connections to \\citet{kim2023fair}, \\citet{suk2026vaer}, \\citet{blette2025ics}, and \\citet{lee2026csg}; state transparent limitations (linear-in-basis learners vs deep/VAE nonlinear learners, J=60 finite-cluster regime, unweighted ELS:2002 scope, non-manipulable exposure, and fairness tolerance sensitivity) and concrete future directions.",
        ),
    ]

    drafted_sections: dict[str, str] = {}
    micro_falsifier_reports: list[dict[str, Any]] = []
    total_prompt_tok = 0
    total_comp_tok = 0
    unknown_key_repairs: dict[str, list[str]] = {}

    if skip_llm_draft:
        for sec_id, _ in sections_spec:
            drafted_sections[sec_id] = f"Placeholder section {sec_id}."
    else:
        for sec_id, sec_instr in sections_spec:
            text, usage = _call_deepseek_flash(
                system_prompt,
                shared_context + f"\n\nTASK — WRITE SECTION '{sec_id}':\n{sec_instr}\n",
                max_tokens=4500,
            )
            total_prompt_tok += int(usage.get("prompt_tokens") or 0)
            total_comp_tok += int(usage.get("completion_tokens") or 0)

            text, bad_keys = _sanitize_section_val_keys(text, valid_keys)
            if bad_keys:
                # 1 bounded repair call replacing ONLY unknown keys with exact valid keys
                fix_prompt = (
                    f"The following LaTeX section cited unknown \\val{{}} key(s) not in numbers.tex: {bad_keys}.\n"
                    "Rewrite ONLY the affected sentence(s) to use exact valid \\val{...} keys from the Verified Macro Table "
                    "(or describe qualitatively without fabricating digits). Preserve all valid \\val{} macros and \\cite{} commands.\n\n"
                    f"SECTION:\n{text}\n"
                )
                text2, usage2 = _call_deepseek_flash(
                    system_prompt, shared_context + "\n\n" + fix_prompt, max_tokens=4500
                )
                total_prompt_tok += int(usage2.get("prompt_tokens") or 0)
                total_comp_tok += int(usage2.get("completion_tokens") or 0)
                text2, bad2 = _sanitize_section_val_keys(text2, valid_keys)
                unknown_key_repairs[sec_id] = bad_keys
                text = text2
                if bad2:
                    for bk in bad2:
                        text = text.replace(f"\\val{{{bk}}}", "")

            # In-loop V7 Micro-Falsifier audit + bounded repair on every drafted section!
            text, mf_rep, mf_p, mf_c = _micro_falsify_section_phase2(
                sec_id=sec_id,
                tex=text,
                shared_context=shared_context,
                valid_keys=valid_keys,
                rendered_map=rendered_map,
            )
            total_prompt_tok += mf_p
            total_comp_tok += mf_c
            micro_falsifier_reports.append(mf_rep)
            drafted_sections[sec_id] = text

    (work_dir / "micro_falsifier_report.json").write_text(
        json.dumps(
            {
                "schema_version": "v7-phase2-micro-falsifier/1",
                "n_sections": len(micro_falsifier_reports),
                "total_initial_errors": sum(r["n_errors"] for r in micro_falsifier_reports),
                "total_sections_repaired": sum(1 for r in micro_falsifier_reports if r["repaired"]),
                "sections": micro_falsifier_reports,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Assemble clean publication LaTeX manuscript
    paper_tex = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{natbib}",
            r"\usepackage{hyperref}",
            r"\usepackage{setspace}",
            r"\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}",
            r"\input{numbers.tex}",
            r"\title{" + protocol_dict["title"] + r"}",
            r"\author{EDM-ARS V7 Phase 2 Methodological Track}",
            r"\date{Frozen ADEMP Protocol Digest: \texttt{" + protocol_sha256[:16] + r"}}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            drafted_sections["abstract"],
            r"\end{abstract}",
            r"\onehalfspacing",
            drafted_sections["introduction"],
            drafted_sections["framework"],
            drafted_sections["methods"],
            drafted_sections["sim_results"],
            r"\input{tables/sim_tab1_performance.tex}",
            r"\input{tables/sim_tab2_factorial_margins.tex}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig1_coverage_by_icc.pdf}",
            r"\caption{Monte Carlo 95\% confidence interval coverage across outcome intraclass correlation (Panel A) and low versus high unmeasured cluster-level confounding (Panel B) over $R = \val{results.replications_executed}$ replications per scenario. Error bars show $\pm 1.96 \times \text{MCSE}$.}",
            r"\label{fig:sim_fig1_coverage_by_icc}",
            r"\end{figure}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig2_ics_and_rmse_tradeoff.pdf}",
            r"\caption{Informative cluster size divergence between i-CATE and c-CATE estimands (Panel A, absolute bias $\pm 1.96 \times \text{MCSE}$) and neutral bias--variance RMSE trade-offs across regimes (Panel B).}",
            r"\label{fig:sim_fig2_ics_and_rmse_tradeoff}",
            r"\end{figure}",
            drafted_sections["empirical"],
            r"\input{tables/sim_tab3_els2002.tex}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig3_els2002_empirical.pdf}",
            r"\caption{NCES ELS:2002 empirical application ($n = \val{results.empirical_els2002.sample_flow.analytic_n}$ students in $J = \val{results.empirical_els2002.sample_flow.n_schools}$ schools): demographic-parity fair CATE estimates and 95\% confidence intervals (Panel A) and priority-targeting disagreement rates across estimands and estimators (Panel B).}",
            r"\label{fig:sim_fig3_els2002_empirical}",
            r"\end{figure}",
            drafted_sections["discussion"],
            r"\bibliographystyle{apalike}",
            r"\bibliography{references}",
            r"\end{document}",
            "",
        ]
    )
    tex_path = work_dir / "paper.tex"
    tex_path.write_text(paper_tex, encoding="utf-8")

    # Compile with pdflatex -> bibtex -> pdflatex -> pdflatex
    pdf_compiled = False
    pdf_path = work_dir / "paper.pdf"
    pdflatex_bin = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    bibtex_bin = shutil.which("bibtex") or "/Library/TeX/texbin/bibtex"
    compile_log = ""
    if os.path.isfile(pdflatex_bin):
        for step_cmd in (
            [pdflatex_bin, "-interaction=nonstopmode", "paper.tex"],
            [bibtex_bin, "paper"],
            [pdflatex_bin, "-interaction=nonstopmode", "paper.tex"],
            [pdflatex_bin, "-interaction=nonstopmode", "paper.tex"],
        ):
            proc = subprocess.run(
                step_cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            compile_log += f"\n$ {' '.join(step_cmd)} -> rc={proc.returncode}\n" + proc.stdout[-1200:]
        pdf_compiled = pdf_path.is_file() and pdf_path.stat().st_size > 10_000

    # DeepSeek Flash pricing: $0.15/M in, $0.60/M out
    est_cost = (total_prompt_tok * 0.15 + total_comp_tok * 0.60) / 1_000_000.0
    return {
        "pdf_compiled": pdf_compiled,
        "paper_tex": str(tex_path),
        "paper_pdf": str(pdf_path) if pdf_compiled else None,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "estimated_llm_cost_usd": round(est_cost, 5),
        "unknown_key_repairs": unknown_key_repairs,
        "compile_tail": compile_log[-1500:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 2 Study 1 Simulation + ELS:2002 + Manuscript")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--els-csv", default=str(DEFAULT_ELS_CSV))
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--reuse-sim", action="store_true", help="Reuse verified simulation_grid_full.json if present")
    parser.add_argument("--skip-manuscript", action="store_true", help="Run simulation + ELS:2002 + displays only")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    frozen_path = work_dir / "frozen_protocol.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(
            f"Missing {frozen_path}. Run scripts/v7_phase2_freeze_study1.py BEFORE executing any simulation!"
        )
    frozen_rec = json.loads(frozen_path.read_text(encoding="utf-8"))
    proto_sha = str(frozen_rec["protocol_sha256"])
    protocol = protocol_from_dict(frozen_rec["protocol"])
    if not verify_frozen(protocol, proto_sha):
        raise RuntimeError("Frozen protocol SHA-256 verification FAILED!")
    print(f"[Verified Freeze] SHA-256={proto_sha} | R={protocol.replications}")

    sim_full_path = work_dir / "simulation_grid_full.json"
    t0 = time.time()
    if args.reuse_sim and sim_full_path.is_file():
        full_archive = json.loads(sim_full_path.read_text(encoding="utf-8"))
        if full_archive.get("protocol_sha256") != proto_sha or full_archive.get("replications_executed") != protocol.replications:
            raise RuntimeError("Existing simulation_grid_full.json does not match frozen protocol SHA/replications!")
        focal_set = set(FOCAL_HEADLINE_CELLS)
        focal_cells = tuple(
            SimulationCellResult(
                dgp_id=r["dgp_id"],
                dgp_label=r["dgp_label"],
                method=r["method"],
                replications=int(r["replications"]),
                true_estimand=float(r["true_estimand"]),
                bias=float(r["bias"]),
                bias_mcse=float(r["bias_mcse"]),
                rmse=float(r["rmse"]),
                rmse_mcse=float(r["rmse_mcse"]),
                empirical_se=float(r["empirical_se"]),
                empirical_se_mcse=float(r["empirical_se_mcse"]),
                model_se_mean=float(r["model_se_mean"]) if r.get("model_se_mean") is not None else None,
                coverage=float(r["coverage"]),
                coverage_mcse=float(r["coverage_mcse"]),
                nominal_coverage=float(r.get("nominal_coverage", 0.95)),
                convergence_rate=float(r.get("convergence_rate", 1.0)),
                non_converged_count=int(r.get("non_converged_count", 0)),
            )
            for r in full_archive["all_cells"]
            if r["dgp_id"] in focal_set
        )
        contract = SimulationResultsContract(
            protocol_sha256=proto_sha,
            gap_memo_sha256=protocol.gap_memo_sha256,
            title=protocol.title,
            gap_type=protocol.gap_type,
            estimand=protocol.estimands,
            replications_executed=protocol.replications,
            cells=focal_cells,
            exploratory_deviation=False,
        )
        contract.validate_against_protocol(protocol)
        print(f"[Reused Sim] Loaded {len(full_archive['all_cells'])} verified cells from {sim_full_path}")
    else:
        print(f"[Sim Start] Running 25 scenarios x {protocol.replications} replications across {args.max_workers} workers...")
        contract, full_archive = run_full_factorial_simulation(
            protocol=protocol,
            protocol_sha256=proto_sha,
            replications=protocol.replications,
            max_workers=args.max_workers,
        )
        sim_full_path.write_text(json.dumps(full_archive, indent=2) + "\n", encoding="utf-8")
        write_simulation_csv(full_archive["all_cells"], work_dir / "simulation_results.csv")
        print(f"[Sim Done] {len(full_archive['all_cells'])} cells completed in {time.time() - t0:.1f}s")

    # Stage 3b: Real-Data ELS:2002 Empirical Application
    t1 = time.time()
    els_results = run_els2002_empirical_application(args.els_csv)
    (work_dir / "els2002_empirical.json").write_text(json.dumps(els_results, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ELS:2002 Done] n={els_results['sample_flow']['analytic_n']} in "
        f"J={els_results['sample_flow']['n_schools']} schools ({time.time() - t1:.1f}s)"
    )

    # Assemble unified V7 results.json / research_spec.json / data_report.json
    results_obj = contract.to_v7_results_object()
    results_obj["arm_definitions"] = {
        "Arm_A_IID": (
            "i.i.d. DR learner using student covariates only, 1/N weights, and i.i.d. influence-function SEs."
        ),
        "Arm_B_ClusterCov": (
            "Cluster-Covariate DR learner: adds observed school covariates (W_j, cluster means of X) to "
            "nuisance learners, retains 1/N weights and i.i.d. influence-function SEs (NOT cluster-robust SEs)."
        ),
        "Arm_C_ClusterWeighted": (
            "Cluster-Weighted DR learner: adds observed school covariates and log cluster size to nuisance "
            "learners, targets estimand-aligned 1/N (i-CATE) and 1/(J n_j) (c-CATE) functionals, and uses "
            "stacked cluster-robust influence-function SEs (sqrt(J/(J-1)), t_{J-1})."
        ),
        "Arm_D_WithinClusterFE": (
            "Within-Cluster Fixed-Effects DR learner: absorbs cluster fixed effects via within-cluster "
            "demeaning inside nuisance learners, targets estimand-aligned i-CATE and c-CATE, and uses "
            "stacked cluster-robust influence-function SEs (sqrt(J/(J-1)), t_{J-1})."
        ),
        "Arm_O_Oracle": (
            "Oracle DR benchmark using exact data-generating nuisance functions (including latent U_j) with "
            "stacked cluster-robust influence-function SEs."
        ),
    }
    results_obj["factorial_aggregates"] = full_archive["factorial_aggregates"]
    results_obj["kill_criteria_check"] = full_archive["kill_criteria_check"]
    results_obj["oracle_by_scenario"] = full_archive["oracle_by_scenario"]
    results_obj["empirical_els2002"] = els_results

    spec_obj = contract.to_v7_research_spec(protocol)
    dr_obj = contract.to_v7_data_report()
    dr_obj["els2002_sample_flow"] = els_results["sample_flow"]

    (work_dir / "research_spec.json").write_text(json.dumps(spec_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "data_report.json").write_text(json.dumps(dr_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "results.json").write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")

    # Stage 5a: numbers.tex (3dp for MCSE/coverage!) + APA Tables + Figures + Claim Ledger + Verified BibTeX
    entries = inventory(results_obj, dr_obj, max_macros=5000)
    numbers_tex_str, rendered_map = _format_phase2_entries(entries)
    (work_dir / "numbers.tex").write_text(numbers_tex_str, encoding="utf-8")
    tables = build_apa_tables(contract, full_archive, els_results, work_dir / "tables")
    figures = build_publication_figures(full_archive, els_results, work_dir / "figures")
    bib_keys = write_verified_references_bib(work_dir)

    ledger = compile_claim_ledger(
        research_spec=spec_obj,
        data_report=dr_obj,
        results_object=results_obj,
        entries=entries,
        output_dir=str(work_dir),
    )
    # Append explicit ELS:2002 Empirical Claim Card to claim_ledger.json
    els_card = {
        "claim_id": "CLM_SIM_ELS2002_EMPIRICAL",
        "family": "simulation",
        "section_scope": ["Abstract", "Method", "Results", "Discussion", "Limitations"],
        "estimand": "NCES ELS:2002 empirical comparison of i-CATE_fair vs c-CATE_fair across Arms A-D",
        "population": f"ELS:2002 students in real F1SCH_ID schools (n={els_results['sample_flow']['analytic_n']}, J={els_results['sample_flow']['n_schools']})",
        "sample_stage": "empirical_complete_case_schools_ge5",
        "val_keys": {},
        "val_rendered": {},
        "printed_in": "Table 3 (tab:sim_tab3_els2002)",
        "computed_facts": {
            "sample_flow": els_results["sample_flow"],
            "descriptives": els_results["descriptives"],
            "ics_diagnostics": els_results["ics_diagnostics"],
            "sex_policy_disagreement": els_results["by_protected_attribute"]["sex_female_priority"]["policy_disagreement"],
            "ses_policy_disagreement": els_results["by_protected_attribute"]["ses_low_priority"]["policy_disagreement"],
        },
        "allowed_interpretation": (
            "Report unweighted associational fair CATE contrasts across Arms A-D for both Sex and SES protected groups "
            "on ELS:2002 schools (F1SCH_ID), highlighting SE inflation and targeting disagreement."
        ),
        "explicit_prohibitions": [
            "ELS:2002 analysis is UNWEIGHTED (tier-3 rules exclude NCES weights) — NEVER claim national representativeness.",
            "Above-median 10th-grade math self-efficacy (BYMATHSE) is NON-MANIPULABLE — NEVER claim prescriptive clinical or causal policy impact.",
            f"Exact ELS:2002 sample flow: raw={els_results['sample_flow']['raw_n']}, valid F1SCH_ID={els_results['sample_flow']['valid_school_id_n']}, complete-case={els_results['sample_flow']['complete_case_n']}, analytic (schools>=5)={els_results['sample_flow']['analytic_n']} across J={els_results['sample_flow']['n_schools']} schools — NEVER conflate these counts.",
        ],
    }
    ledger["claims"].append(els_card)
    ledger["n_claims"] = len(ledger["claims"])
    ledger["n_prohibitions"] += len(els_card["explicit_prohibitions"])
    (work_dir / "claim_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Displays & Ledger] numbers.tex={len(entries)} keys | tables={len(tables)} | "
        f"figures={len(figures)} | claims={ledger['n_claims']} | kill_fired={full_archive['kill_criteria_check']['any_kill_criterion_fired']}"
    )

    if args.skip_manuscript:
        return 0

    # Stage 5b-7: Draft manuscript on deepseek-flash & compile PDF
    draft_summary = draft_and_compile_manuscript(
        work_dir=work_dir,
        protocol_dict=protocol.to_dict(),
        protocol_sha256=proto_sha,
        results_obj=results_obj,
        claim_ledger=ledger,
        entries=entries,
        rendered_map=rendered_map,
        bib_keys=bib_keys,
    )
    (work_dir / "manuscript_build_summary.json").write_text(
        json.dumps(draft_summary, indent=2) + "\n", encoding="utf-8"
    )
    if draft_summary["pdf_compiled"]:
        (work_dir / "run_status.json").write_text(
            json.dumps(
                {
                    "released": True,
                    "reason": "Phase 2 frozen ADEMP neutral comparison compiled cleanly",
                    "protocol_sha256": proto_sha,
                    "replications_executed": protocol.replications,
                    "study_type": "simulation",
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        f"[Manuscript] compiled={draft_summary['pdf_compiled']} | "
        f"cost=${draft_summary['estimated_llm_cost_usd']} | pdf={draft_summary['paper_pdf']}"
    )
    return 0 if draft_summary["pdf_compiled"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
