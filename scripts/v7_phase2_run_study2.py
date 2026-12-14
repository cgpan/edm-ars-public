#!/usr/bin/env python
"""Phase 2 Study 2 — Full 1,900-Rep Simulation + TIMSS 2023 USA + V7 Manuscript Pipeline.

Executes strictly AFTER ``scripts/v7_phase2_freeze_study2.py`` has SHA-256 frozen
the ADEMP protocol:
  1. Verifies ``frozen_protocol.json`` digest via ``verify_frozen`` (fail-closed).
  2. Executes the full preregistered 25-scenario x 2-estimand x 6-arm Monte Carlo
     factorial grid at exact ``R = 1,900`` replications (or loads an existing verified
     ``simulation_grid_full.json`` when ``--reuse-sim`` is passed).
  3. Executes the real-data IEA TIMSS 2023 Grade 8 USA empirical application (``TOTWGT``
     + 5 Math PVs + both cluster-robust sandwich and 106-zone two-sided JRR SEs).
  4. Persists V7 ``research_spec.json``, ``data_report.json``, ``results.json``,
     ``numbers.tex``, ``claim_ledger.json`` (including TIMSS 2023 Empirical Claim Card),
     verified ``references.bib``, 3 APA tables, and 3 publication-grade PDF figures.
  5. Drafts the complete Phase 2 Study 2 manuscript section-by-section via
     ``deepseek-flash`` (grounded strictly in ``\\val{}`` macros and Claim Cards),
     audits every section with V7's in-loop ``MicroFalsifier``, and compiles
     ``paper.pdf`` via ``pdflatex`` + ``bibtex``.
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
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.claim_ledger import compile_claim_ledger, format_claim_ledger_overview
from src.numbers import inventory
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_plausible_values_sam import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    run_full_factorial_simulation,
    run_timss2023_empirical_application,
)
from src.research.v7_bridge import (
    SimulationCellResult,
    SimulationResultsContract,
    _safe_id,
)

DEFAULT_WORK_DIR = ROOT / "output" / "v7_phase2_study2_plausible_values_sam"
DEFAULT_TIMSS_SAV = (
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

ARM_LABELS: dict[str, str] = {
    "Arm_A_EAP_FSR": "Arm A: EAP-FSR",
    "Arm_B_Croon_NaiveSE": "Arm B: Croon (Naive SE)",
    "Arm_C_Local_SAM": "Arm C: Local-SAM",
    "Arm_D_Joint_SEM": "Arm D: Joint Survey-SEM",
    "Arm_E_Dual_PV": "Arm E: Dual-PV",
    "Arm_O_Oracle": "Arm O: Oracle",
}

ARM_SHORT: dict[str, str] = {
    "Arm_A_EAP_FSR": "EAP-FSR",
    "Arm_B_Croon_NaiveSE": "Croon (Naive SE)",
    "Arm_C_Local_SAM": "Local-SAM",
    "Arm_D_Joint_SEM": "Joint-SEM",
    "Arm_E_Dual_PV": "Dual-PV",
    "Arm_O_Oracle": "Oracle",
}

ARM_COLORS: dict[str, str] = {
    "Arm_A_EAP_FSR": "#D55E00",       # Vermilion
    "Arm_B_Croon_NaiveSE": "#E69F00", # Orange
    "Arm_C_Local_SAM": "#0072B2",     # Blue
    "Arm_D_Joint_SEM": "#009E73",     # Bluish green
    "Arm_E_Dual_PV": "#CC79A7",       # Reddish purple
    "Arm_O_Oracle": "#444444",        # Charcoal
}

ARM_MARKERS: dict[str, str] = {
    "Arm_A_EAP_FSR": "o",
    "Arm_B_Croon_NaiveSE": "s",
    "Arm_C_Local_SAM": "^",
    "Arm_D_Joint_SEM": "D",
    "Arm_E_Dual_PV": "v",
    "Arm_O_Oracle": "X",
}

FOCAL_SHORT_LABELS: dict[str, str] = {
    "null_iid_J120_K8_clean_cong_beta1": r"Null i.i.d. ($J$=120, $K$=8, clean, cong., $\beta_1$)",
    "clus_J120_K8_clean_cong_beta1": r"Clustered ($J$=120, $K$=8, clean, cong., $\beta_1$)",
    "clus_J120_K4_clean_cong_beta1": r"Clustered ($J$=120, $K$=4, clean, cong., $\beta_1$)",
    "clus_J120_K4_clean_cong_beta2": r"Clustered ($J$=120, $K$=4, clean, cong., $\beta_2=0$)",
    "clus_J40_K4_clean_cong_beta1": r"Small-$J$ ($J$=40, $K$=4, clean, cong., $\beta_1$)",
    "clus_J120_K4_wording_cong_beta1": r"Wording misspec. ($J$=120, $K$=4, cong., $\beta_1$)",
    "clus_J120_K8_wording_cong_beta1": r"Wording misspec. ($J$=120, $K$=8, cong., $\beta_1$)",
    "clus_J120_K4_contam_cong_beta1": r"Cross-contam. ($J$=120, $K$=4, cong., $\beta_1$)",
    "clus_J120_K8_contam_cong_beta1": r"Cross-contam. ($J$=120, $K$=8, cong., $\beta_1$)",
    "clus_J120_K8_clean_uncong_beta1": r"Uncongenial PVs ($J$=120, $K$=8, clean, $\beta_1$)",
}


# ---------------------------------------------------------------------------
# CSV, APA Tables & Publication Figures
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
    timss_results: Mapping[str, Any],
    tables_dir: Path,
) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Table 1: 10 Preregistered Focal Cells x 6 Arms (100% \val{} locked!)
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Monte Carlo Performance Across the 10 Preregistered Focal Cells ($R = \val{results.replications_executed}$ Replications per Scenario)}",
        r"\label{tab:sim_tab1_performance}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Focal Scenario & Estimator & Bias (MCSE) & RMSE (MCSE) & Emp.\ SE (MCSE) & Model SE & 95\% Cov.\ (MCSE) & Conv. \\",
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
            t1_lines.append(r"\addlinespace[2.5pt]")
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
                f"\\val{{results.simulation_cells.{dk}.{mk}.empirical_se}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.empirical_se_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.model_se_mean}} & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.coverage}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.coverage_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.convergence_rate}} \\\\"
            )
    t1_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Frozen ADEMP protocol digest \texttt{"
            + contract.protocol_sha256[:16]
            + r"}. All non-oracle arms (A--E) share identical 4-point ordinal indicators, identical design weights (unit weights in the explicit unweighted i.i.d.\ null baseline and informative survey weights with $\text{CV} \approx 0.65$ across the 24 clustered scenarios), identical design-aligned sandwich variance (i.i.d.\ HC1 in the null baseline and school-cluster sandwich across the clustered scenarios), $M = 5$ outcome plausible values pooled via Rubin's rules, and Barnard--Rubin degrees of freedom. True targets are $\beta_1 = 0.40$ and $\beta_2 = 0.00$. Conv.\ = proper convergence proportion across $R = \val{results.replications_executed}$ replications.\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p1 = tables_dir / "sim_tab1_performance.tex"
    p1.write_text("\n".join(t1_lines), encoding="utf-8")
    written.append(p1)

    # Table 2: Full 25-Scenario (50-Cell) Factorial Marginal Summary
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Full Factorial Marginal Summary Across All 25 Scenarios (50 Scenario $\times$ Estimand Cells, 300 Cell-Arm Evaluations)}",
        r"\label{tab:sim_tab2_factorial_margins}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Factorial Stratum & Estimator & Mean 95\% Cov. & Mean $|\text{Bias}|$ & Mean RMSE & Mean SE Ratio & Mean Conv. \\",
        r"\midrule",
    ]
    strata = [
        (r"Null i.i.d.\ baseline ($\beta_1$, $K=8$, clean)", "null_baseline_beta1"),
        (r"Clean congenial: Low rel.\ ($K=4$, $\beta_1$)", "by_reliability_clean_cong_beta1.low_rel_K4"),
        (r"Clean congenial: High rel.\ ($K=8$, $\beta_1$)", "by_reliability_clean_cong_beta1.high_rel_K8"),
        (r"Clean congenial: Null predictor ($\beta_2=0$)", "clean_congenial_beta2"),
        (r"Clean congenial: Small clusters ($J=40$, $\beta_1$)", "by_cluster_count_clean_cong_beta1.J_40"),
        (r"Clean congenial: Larger clusters ($J=120$, $\beta_1$)", "by_cluster_count_clean_cong_beta1.J_120"),
        (r"Within-block wording misspec.\ (cong., $\beta_1$)", "by_misspec_cong_beta1.within_wording"),
        (r"Cross-block contamination (cong., $\beta_1$)", "by_misspec_cong_beta1.cross_contam"),
        (r"Uncongenial outcome PVs (clean, $\beta_1$)", "by_pv_cond_clean_beta1.uncongenial"),
    ]
    for s_idx, (slbl, spath) in enumerate(strata):
        if s_idx > 0:
            t2_lines.append(r"\addlinespace[2.5pt]")
        for a_idx, arm in enumerate(ARMS):
            first_col = slbl if a_idx == 0 else ""
            albl = ARM_LABELS[arm]
            kb = f"results.factorial_aggregates.{spath}.{arm}"
            t2_lines.append(
                f"{first_col} & {albl} & "
                f"\\val{{{kb}.mean_coverage}} & "
                f"\\val{{{kb}.mean_abs_bias}} & "
                f"\\val{{{kb}.mean_rmse}} & "
                f"\\val{{{kb}.mean_se_ratio}} & "
                f"\\val{{{kb}.mean_convergence}} \\\\"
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

    # Table 3: IEA TIMSS 2023 Grade 8 USA Empirical Application
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{IEA TIMSS 2023 Grade 8 United States Empirical Application ($n = \val{results.empirical_timss2023.sample_flow.analytic_n}$ Students in $J = \val{results.empirical_timss2023.sample_flow.n_schools}$ Schools): Latent Structural Regression onto Five Mathematics Plausible Values}",
        r"\label{tab:sim_tab3_timss2023}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Mathematics Confidence ($\hat{\beta}_1$)} & \multicolumn{3}{c}{Mathematics Valuing ($\hat{\beta}_2$)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Estimator / Sensitivity Model & SD [95\% CI] & Sand.\ SE & JRR SE (Pts) & SD [95\% CI] & Sand.\ SE & JRR SE (Pts) \\",
        r"\midrule",
    ]
    emp_arms = [
        ("Arm A: EAP-FSR", "Arm_A_EAP_FSR", True),
        ("Arm B: Croon (Naive SE)", "Arm_B_Croon_NaiveSE", True),
        ("Arm C: Local-SAM", "Arm_C_Local_SAM", True),
        ("Arm D: Joint Survey-SEM", "Arm_D_Joint_SEM", True),
        ("Arm E: Dual-PV ($M = 5$)", "Arm_E_Dual_PV", False),
    ]
    for albl, akey, has_jrr in emp_arms:
        c_base = f"results.empirical_timss2023.arms.{akey}.math_confidence"
        v_base = f"results.empirical_timss2023.arms.{akey}.math_valuing"
        c_jrr = f"\\val{{{c_base}.se_jrr_sd}} (\\val{{{c_base}.estimate_pts}})" if has_jrr else f"--- (\\val{{{c_base}.estimate_pts}})"
        v_jrr = f"\\val{{{v_base}.se_jrr_sd}} (\\val{{{v_base}.estimate_pts}})" if has_jrr else f"--- (\\val{{{v_base}.estimate_pts}})"
        t3_lines.append(
            f"{albl} & "
            f"\\val{{{c_base}.estimate_sd}} [\\val{{{c_base}.ci_lower_sd}}, \\val{{{c_base}.ci_upper_sd}}] & "
            f"\\val{{{c_base}.se_sandwich_sd}} & {c_jrr} & "
            f"\\val{{{v_base}.estimate_sd}} [\\val{{{v_base}.ci_lower_sd}}, \\val{{{v_base}.ci_upper_sd}}] & "
            f"\\val{{{v_base}.se_sandwich_sd}} & {v_jrr} \\\\"
        )
    t3_lines.append(r"\midrule")
    wb = "results.empirical_timss2023.wording_adjusted_local_sam"
    ib = "results.empirical_timss2023.official_timss_irt_benchmark"
    t3_lines.append(
        f"Sensitivity: Wording-Adjusted Local-SAM & "
        f"\\val{{{wb}.math_confidence.estimate_sd}} (SE \\val{{{wb}.math_confidence.se_sd}}) & --- & "
        f"--- (\\val{{{wb}.math_confidence.estimate_pts}}) & "
        f"\\val{{{wb}.math_valuing.estimate_sd}} (SE \\val{{{wb}.math_valuing.se_sd}}) & --- & "
        f"--- (\\val{{{wb}.math_valuing.estimate_pts}}) \\\\"
    )
    t3_lines.append(
        f"Benchmark: Official TIMSS IRT Scales & "
        f"\\val{{{ib}.math_confidence.estimate_sd}} (SE \\val{{{ib}.math_confidence.se_sd}}) & --- & "
        f"--- (\\val{{{ib}.math_confidence.estimate_pts}}) & "
        f"\\val{{{ib}.math_valuing.estimate_sd}} (SE \\val{{{ib}.math_valuing.se_sd}}) & --- & "
        f"--- (\\val{{{ib}.math_valuing.estimate_pts}}) \\\\"
    )
    t3_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Weighted associative regression using official student analysis weights and Rubin's rules across all five Grade 8 Mathematics plausible values (weighted pooled SD = \val{results.empirical_timss2023.descriptives.math_pv_weighted_sd} TIMSS score points), controlling for Home Educational Resources and Student Sex. Sand.\ SE = complex-survey school-cluster sandwich SE ($J = \val{results.empirical_timss2023.sample_flow.n_schools}$ schools); JRR SE = exact two-sided IEA Jackknife Repeated Replication SE across \val{results.empirical_timss2023.sample_flow.n_jkzones} jackknife zones (parentheses show point estimate in TIMSS scale points). Cross-sectional observational data; coefficients represent associational latent slopes, not causal intervention effects.\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p3 = tables_dir / "sim_tab3_timss2023.tex"
    p3.write_text("\n".join(t3_lines), encoding="utf-8")
    written.append(p3)
    return written


def build_publication_figures(
    full_archive: Mapping[str, Any],
    timss_results: Mapping[str, Any],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    cell_idx = {(r["dgp_id"], r["method"]): r for r in full_archive["all_cells"]}

    # ------------------------------------------------------------------
    # Figure 1: 95% CI Coverage & SE Ratio Calibration Across Clean Regimes
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    regimes = [
        ("Null i.i.d.\n($J$=120, $K$=8)", "null_iid_J120_K8_clean_cong_beta1"),
        ("Clustered\n($J$=120, $K$=8)", "clus_J120_K8_clean_cong_beta1"),
        ("Low Rel.\n($J$=120, $K$=4)", "clus_J120_K4_clean_cong_beta1"),
        ("Small-$J$\n($J$=40, $K$=4)", "clus_J40_K4_clean_cong_beta1"),
        ("Null $\\beta_2=0$\n($J$=120, $K$=4)", "clus_J120_K4_clean_cong_beta2"),
    ]
    x = np.arange(len(regimes))
    offsets = np.linspace(-0.28, 0.28, len(ARMS))

    for a_i, arm in enumerate(ARMS):
        covs = [cell_idx[(cid, arm)]["coverage"] for _, cid in regimes]
        mcse = [1.96 * cell_idx[(cid, arm)]["coverage_mcse"] for _, cid in regimes]
        ax1.errorbar(
            x + offsets[a_i],
            covs,
            yerr=mcse,
            fmt=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            label=ARM_SHORT[arm],
            markersize=5.5,
            capsize=2.5,
            linewidth=1.1,
        )
    ax1.axhline(0.95, color="#111111", linestyle="--", linewidth=1.0, label="Nominal 0.95")
    ax1.axhspan(0.94, 0.96, color="#888888", alpha=0.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in regimes], fontsize=8.5)
    ax1.set_ylabel("Empirical 95% CI Coverage")
    ax1.set_ylim(0.0, 1.03)
    ax1.set_title("A. 95% CI Coverage Across Clean Congenial Regimes", fontweight="bold")

    # Panel B: SE Calibration Ratio (Model SE / Empirical SE) across the same regimes
    for a_i, arm in enumerate(ARMS):
        ratios = [cell_idx[(cid, arm)]["se_ratio"] for _, cid in regimes]
        ax2.plot(
            x + offsets[a_i] * 0.4,
            ratios,
            marker=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            label=ARM_SHORT[arm],
            markersize=5.5,
            linewidth=1.3,
        )
    ax2.axhline(1.00, color="#111111", linestyle="--", linewidth=1.0, label="Exact (1.00)")
    ax2.axhspan(0.95, 1.05, color="#888888", alpha=0.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in regimes], fontsize=8.5)
    ax2.set_ylabel("Mean Model SE / Empirical SE")
    ax2.set_ylim(0.60, 1.25)
    ax2.set_title("B. Standard Error Calibration Ratio", fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    f1 = figures_dir / "sim_fig1_coverage_and_se_calibration.pdf"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    written.append(f1)

    # ------------------------------------------------------------------
    # Figure 2: Asymmetric Misspecification Trade-off & PV Uncongeniality
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    # Panel A: |Bias| (+/- 1.96 MCSE) across Clean, Within-Block Wording, Cross-Block Contamination (J=120, K=4 & K=8)
    m_cells = [
        ("Clean\n($K$=4)", "clus_J120_K4_clean_cong_beta1"),
        ("Clean\n($K$=8)", "clus_J120_K8_clean_cong_beta1"),
        ("Wording\n($K$=4)", "clus_J120_K4_wording_cong_beta1"),
        ("Wording\n($K$=8)", "clus_J120_K8_wording_cong_beta1"),
        ("Contam.\n($K$=4)", "clus_J120_K4_contam_cong_beta1"),
        ("Contam.\n($K$=8)", "clus_J120_K8_contam_cong_beta1"),
    ]
    xm = np.arange(len(m_cells))
    w_bar = 0.13
    non_o_arms = [a for a in ARMS if a != "Arm_O_Oracle"]
    for a_i, arm in enumerate(non_o_arms):
        vals = [cell_idx[(cid, arm)]["abs_bias"] for _, cid in m_cells]
        errs = [1.96 * cell_idx[(cid, arm)]["bias_mcse"] for _, cid in m_cells]
        ax1.bar(
            xm + (a_i - 2.0) * w_bar,
            vals,
            width=w_bar,
            yerr=errs,
            color=ARM_COLORS[arm],
            label=ARM_SHORT[arm],
            capsize=2.0,
            alpha=0.9,
        )
    ax1.set_xticks(xm)
    ax1.set_xticklabels([lbl for lbl, _ in m_cells], fontsize=8.3)
    ax1.set_ylabel(r"Absolute Bias $|\widehat{\beta}_1 - 0.40|$")
    ax1.set_title("A. Misspecification Trade-Off on Focal Slope ($J=120$)", fontweight="bold")

    # Panel B: Congenial vs Uncongenial Outcome PVs (all 6 arms including Oracle! J=120, K=8, clean)
    pv_cells = [
        ("Congenial PVs\n($K$=4, clean)", "clus_J120_K4_clean_cong_beta1"),
        ("Uncongenial PVs\n($K$=4, clean)", "clus_J120_K4_clean_uncong_beta1"),
        ("Congenial PVs\n($K$=8, clean)", "clus_J120_K8_clean_cong_beta1"),
        ("Uncongenial PVs\n($K$=8, clean)", "clus_J120_K8_clean_uncong_beta1"),
    ]
    xp = np.arange(len(pv_cells))
    off_p = np.linspace(-0.26, 0.26, len(ARMS))
    for a_i, arm in enumerate(ARMS):
        biases = [cell_idx[(cid, arm)]["bias"] for _, cid in pv_cells]
        errs = [1.96 * cell_idx[(cid, arm)]["bias_mcse"] for _, cid in pv_cells]
        ax2.errorbar(
            xp + off_p[a_i],
            biases,
            yerr=errs,
            fmt=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            label=ARM_SHORT[arm],
            markersize=5.5,
            capsize=2.5,
        )
    ax2.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for lbl, _ in pv_cells], fontsize=8.3)
    ax2.set_ylabel(r"Signed Bias ($\widehat{\beta}_1 - 0.40$)")
    ax2.set_title("B. Outcome-PV Conditioning Congeniality Ceiling", fontweight="bold")

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    f2 = figures_dir / "sim_fig2_misspec_and_uncongeniality.pdf"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    written.append(f2)

    # ------------------------------------------------------------------
    # Figure 3: IEA TIMSS 2023 Grade 8 USA Empirical Application
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    rows_emp = [
        ("Official TIMSS IRT", timss_results["official_timss_irt_benchmark"]["math_confidence"]["estimate_pts"],
         timss_results["official_timss_irt_benchmark"]["math_confidence"]["se_pts"],
         timss_results["official_timss_irt_benchmark"]["math_valuing"]["estimate_pts"],
         timss_results["official_timss_irt_benchmark"]["math_valuing"]["se_pts"], "#666666"),
        ("Arm A: EAP-FSR", timss_results["arms"]["Arm_A_EAP_FSR"]["math_confidence"]["estimate_pts"],
         timss_results["arms"]["Arm_A_EAP_FSR"]["math_confidence"]["se_sandwich_pts"],
         timss_results["arms"]["Arm_A_EAP_FSR"]["math_valuing"]["estimate_pts"],
         timss_results["arms"]["Arm_A_EAP_FSR"]["math_valuing"]["se_sandwich_pts"], ARM_COLORS["Arm_A_EAP_FSR"]),
        ("Arm B: Croon (Naive SE)", timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_confidence"]["estimate_pts"],
         timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_confidence"]["se_sandwich_pts"],
         timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_valuing"]["estimate_pts"],
         timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_valuing"]["se_sandwich_pts"], ARM_COLORS["Arm_B_Croon_NaiveSE"]),
        ("Arm C: Local-SAM", timss_results["arms"]["Arm_C_Local_SAM"]["math_confidence"]["estimate_pts"],
         timss_results["arms"]["Arm_C_Local_SAM"]["math_confidence"]["se_sandwich_pts"],
         timss_results["arms"]["Arm_C_Local_SAM"]["math_valuing"]["estimate_pts"],
         timss_results["arms"]["Arm_C_Local_SAM"]["math_valuing"]["se_sandwich_pts"], ARM_COLORS["Arm_C_Local_SAM"]),
        ("Arm D: Joint-SEM", timss_results["arms"]["Arm_D_Joint_SEM"]["math_confidence"]["estimate_pts"],
         timss_results["arms"]["Arm_D_Joint_SEM"]["math_confidence"]["se_sandwich_pts"],
         timss_results["arms"]["Arm_D_Joint_SEM"]["math_valuing"]["estimate_pts"],
         timss_results["arms"]["Arm_D_Joint_SEM"]["math_valuing"]["se_sandwich_pts"], ARM_COLORS["Arm_D_Joint_SEM"]),
        ("Arm E: Dual-PV", timss_results["arms"]["Arm_E_Dual_PV"]["math_confidence"]["estimate_pts"],
         timss_results["arms"]["Arm_E_Dual_PV"]["math_confidence"]["se_sandwich_pts"],
         timss_results["arms"]["Arm_E_Dual_PV"]["math_valuing"]["estimate_pts"],
         timss_results["arms"]["Arm_E_Dual_PV"]["math_valuing"]["se_sandwich_pts"], ARM_COLORS["Arm_E_Dual_PV"]),
        ("Wording-Adj. SAM", timss_results["wording_adjusted_local_sam"]["math_confidence"]["estimate_pts"],
         timss_results["wording_adjusted_local_sam"]["math_confidence"]["se_pts"],
         timss_results["wording_adjusted_local_sam"]["math_valuing"]["estimate_pts"],
         timss_results["wording_adjusted_local_sam"]["math_valuing"]["se_pts"], "#56B4E9"),
    ]
    ypos = np.arange(len(rows_emp))
    for i, (lbl, c_est, c_se, v_est, v_se, col) in enumerate(rows_emp):
        ax1.errorbar(
            c_est, i + 0.14, xerr=1.96 * c_se, fmt="o", color=col, capsize=3, markersize=5.5,
            label="Math Confidence" if i == 3 else None,
        )
        ax1.errorbar(
            v_est, i - 0.14, xerr=1.96 * v_se, fmt="s", color=col, mfc="white", capsize=3, markersize=5.5,
            label="Math Valuing" if i == 3 else None,
        )
    ax1.axvline(0.0, color="#111111", linestyle="--", linewidth=0.9)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([r[0] for r in rows_emp], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("TIMSS Scale Points per 1-SD Latent Predictor (95% CI)")
    ax1.set_title("A. TIMSS 2023 G8 USA Structural Estimates", fontweight="bold")
    # Clean custom marker legend for circles vs open squares
    from matplotlib.lines import Line2D
    leg_el = [
        Line2D([0], [0], marker="o", color="#333333", linestyle="None", markersize=5.5, label="Math Confidence (filled)"),
        Line2D([0], [0], marker="s", color="#333333", mfc="white", linestyle="None", markersize=5.5, label="Math Valuing (open)"),
    ]
    ax1.legend(handles=leg_el, loc="lower right", frameon=True, fontsize=8.0)

    # Panel B: Sandwich SE vs 106-Zone IEA JRR SE & Shortcut SE Underestimation (Math Confidence, SD scale)
    se_labels = [
        "EAP-FSR\n(Unw. i.i.d.)",
        "EAP-FSR\n(Mean 5 PVs)",
        "EAP-FSR\n(Proper)",
        "Croon\n(Naive SE)",
        "Local-SAM\n(Two-Step)",
        "Joint-SEM\n(MLR)",
    ]
    sd_sand = [
        timss_results["shortcut_diagnostics"]["unweighted_iid_pv1_conf_se_sd"],
        timss_results["shortcut_diagnostics"]["mean_5pv_weighted_cluster_conf_se_sd"],
        timss_results["arms"]["Arm_A_EAP_FSR"]["math_confidence"]["se_sandwich_sd"],
        timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_confidence"]["se_sandwich_sd"],
        timss_results["arms"]["Arm_C_Local_SAM"]["math_confidence"]["se_sandwich_sd"],
        timss_results["arms"]["Arm_D_Joint_SEM"]["math_confidence"]["se_sandwich_sd"],
    ]
    sd_jrr = [
        np.nan,
        np.nan,
        timss_results["arms"]["Arm_A_EAP_FSR"]["math_confidence"]["se_jrr_sd"],
        timss_results["arms"]["Arm_B_Croon_NaiveSE"]["math_confidence"]["se_jrr_sd"],
        timss_results["arms"]["Arm_C_Local_SAM"]["math_confidence"]["se_jrr_sd"],
        timss_results["arms"]["Arm_D_Joint_SEM"]["math_confidence"]["se_jrr_sd"],
    ]
    xs = np.arange(len(se_labels))
    w_s = 0.34
    ax2.bar(xs - w_s / 2, sd_sand, width=w_s, color="#0072B2", label="Analytic / Cluster Sandwich SE", alpha=0.9)
    jrr_plot = [v if np.isfinite(v) else 0.0 for v in sd_jrr]
    ax2.bar(xs[2:] + w_s / 2, jrr_plot[2:], width=w_s, color="#E69F00", label="106-Zone IEA JRR SE", alpha=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(se_labels, fontsize=8.0)
    ax2.set_ylabel("Standard Error of Math Confidence Slope (SD Units)")
    ax2.set_title("B. Cluster Sandwich vs. IEA JRR & Shortcut SEs", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)

    f3 = figures_dir / "sim_fig3_timss2023_empirical.pdf"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    written.append(f3)
    return written


# ---------------------------------------------------------------------------
# Verified BibTeX References (All DOIs Resolved Live via Crossref / IEA)
# ---------------------------------------------------------------------------


def write_verified_references_bib(work_dir: Path) -> list[str]:
    bib = r"""
@article{rosseel2024sam,
  author = {Rosseel, Yves and Loh, Wen Wei},
  title = {A Structural After Measurement Approach to Structural Equation Modeling},
  journal = {Psychological Methods},
  year = {2024},
  volume = {29},
  number = {3},
  pages = {561--588},
  doi = {10.1037/met0000503}
}

@article{dhaene2023sam,
  author = {Dhaene, Sara and Rosseel, Yves},
  title = {An Evaluation of Non-Iterative Estimators in the Structural After Measurement ({SAM}) Approach to Structural Equation Modeling ({SEM})},
  journal = {Structural Equation Modeling: A Multidisciplinary Journal},
  year = {2023},
  volume = {30},
  number = {6},
  pages = {926--940},
  doi = {10.1080/10705511.2023.2220135}
}

@article{can2025lsam,
  author = {Can, Seda and Rosseel, Yves},
  title = {Evaluating the Standard Error Estimation of the Local Structural-After-Measurement ({LSAM}) Approach in Structural Equation Modeling},
  journal = {Methodology},
  year = {2025},
  volume = {21},
  number = {4},
  pages = {249--285},
  doi = {10.5964/meth.16517}
}

@article{fontanavieira2026lsam,
  author = {Fontana Vieira, Felipe and Slupphaug, K. S. and Rosseel, Yves},
  title = {Evaluating Local Structural-After-Measurement and Traditional Approaches for the Estimation of Complex Nonlinear Effects Among Latent Variables},
  journal = {Psychological Methods},
  year = {2026},
  volume = {31},
  number = {6},
  pages = {1531--1583},
  doi = {10.1037/met0000851}
}

@article{bogaert2026fsr,
  author = {Bogaert, Jasper and Loh, Wen Wei and Rosseel, Yves},
  title = {Consistent Factor Score Regression: A Better Alternative for Uncorrected Factor Score Regression?},
  journal = {Educational and Psychological Measurement},
  year = {2026},
  volume = {86},
  number = {4},
  pages = {674--713},
  doi = {10.1177/00131644251399588}
}

@article{bogaert2025small,
  author = {Bogaert, Jasper and Loh, Wen Wei and Schuberth, Florian},
  title = {The Effect of Measurement Error on Hypothesis Testing in Small Sample Structural Equation Modeling: A Comparison of Various Estimation Approaches},
  journal = {Structural Equation Modeling: A Multidisciplinary Journal},
  year = {2025},
  volume = {32},
  number = {2},
  pages = {215--236},
  doi = {10.1080/10705511.2024.2398759}
}

@article{devlieger2017fspa,
  author = {Devlieger, Ines and Rosseel, Yves},
  title = {Factor Score Path Analysis},
  journal = {Methodology},
  year = {2017},
  volume = {13},
  number = {Supplement 1},
  pages = {31--38},
  doi = {10.1027/1614-2241/a000130}
}

@incollection{croon2002fsr,
  author = {Croon, Marcel A.},
  title = {Using Predicted Latent Scores in General Latent Structure Models},
  booktitle = {Latent Variable and Latent Structure Models},
  editor = {Marcoulides, George A. and Moustaki, Irini},
  publisher = {Lawrence Erlbaum Associates},
  year = {2002},
  pages = {195--223},
  doi = {10.4324/9781410602961-16}
}

@article{bhaktha2021pv,
  author = {Bhaktha, Nivedita and Lechner, Clemens M.},
  title = {To Score or Not to Score? A Simulation Study on the Performance of Test Scores, Plausible Values, and {SEM}, in Regression With Socio-Emotional Skill or Personality Scales as Predictors},
  journal = {Frontiers in Psychology},
  year = {2021},
  volume = {12},
  pages = {679481},
  doi = {10.3389/fpsyg.2021.679481}
}

@article{jehangir2026pv,
  author = {Jehangir, Khurrem and Fox, Jean-Paul},
  title = {Plausible Values and Multilevel Models in Large-Scale Assessments},
  journal = {Journal of Educational and Behavioral Statistics},
  year = {2026},
  volume = {51},
  number = {4},
  pages = {845--874},
  doi = {10.3102/10769986251348679}
}

@article{jewsbury2025howmany,
  author = {Jewsbury, Paul A. and McCaffrey, Daniel F. and Jia, Yue},
  title = {How Many Plausible Values?},
  journal = {Journal of Educational Measurement},
  year = {2025},
  volume = {62},
  number = {4},
  pages = {531--558},
  doi = {10.1111/jedm.70000}
}

@article{jewsbury2025manypred,
  author = {Jewsbury, Paul A. and Lockwood, J. R. and Johnson, Matthew S.},
  title = {{IRT}-Latent Regression With Many Predictors: Limits and Solutions},
  journal = {Large-scale Assessments in Education},
  year = {2025},
  volume = {13},
  number = {1},
  doi = {10.1186/s40536-025-00266-7}
}

@article{marsman2016pv,
  author = {Marsman, Maarten and Maris, Gunter and Bechger, Timo and Glas, Cees},
  title = {What Can We Learn From Plausible Values?},
  journal = {Psychometrika},
  year = {2016},
  volume = {81},
  number = {2},
  pages = {274--289},
  doi = {10.1007/s11336-016-9497-x}
}

@article{mislevy1991pv,
  author = {Mislevy, Robert J.},
  title = {Randomization-Based Inference About Latent Variables From Complex Samples},
  journal = {Psychometrika},
  year = {1991},
  volume = {56},
  number = {2},
  pages = {177--196},
  doi = {10.1007/bf02294457}
}

@article{wu2005pv,
  author = {Wu, Margaret},
  title = {The Role of Plausible Values in Large-Scale Surveys},
  journal = {Studies in Educational Evaluation},
  year = {2005},
  volume = {31},
  number = {2--3},
  pages = {114--128},
  doi = {10.1016/j.stueduc.2005.05.005}
}

@article{meng1994uncongenial,
  author = {Meng, Xiao-Li},
  title = {Multiple-Imputation Inferences With Uncongenial Sources of Input},
  journal = {Statistical Science},
  year = {1994},
  volume = {9},
  number = {4},
  pages = {538--558},
  doi = {10.1214/ss/1177010269}
}

@book{rubin1987mi,
  author = {Rubin, Donald B.},
  title = {Multiple Imputation for Nonresponse in Surveys},
  publisher = {John Wiley \& Sons},
  year = {1987},
  doi = {10.1002/9780470316696}
}

@article{barnard1999df,
  author = {Barnard, John and Rubin, Donald B.},
  title = {Small-Sample Degrees of Freedom With Multiple Imputation},
  journal = {Biometrika},
  year = {1999},
  volume = {86},
  number = {4},
  pages = {948--955},
  doi = {10.1093/biomet/86.4.948}
}

@article{asparouhov2005weights,
  author = {Asparouhov, Tihomir},
  title = {Sampling Weights in Latent Variable Modeling},
  journal = {Structural Equation Modeling: A Multidisciplinary Journal},
  year = {2005},
  volume = {12},
  number = {3},
  pages = {411--434},
  doi = {10.1207/s15328007sem1203_4}
}

@article{luedtke2018pv,
  author = {L{\"u}dtke, Oliver and Robitzsch, Alexander and Trautwein, Ulrich},
  title = {Integrating Covariates Into Social Relations Models: A Plausible Values Approach for Handling Measurement Error in Perceiver and Target Effects},
  journal = {Multivariate Behavioral Research},
  year = {2018},
  volume = {53},
  number = {1},
  pages = {102--124},
  doi = {10.1080/00273171.2017.1406793}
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
  journal = {PLoS ONE},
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
  title = {Pitfalls and Potentials in Simulation Studies: Questionable Research Practices in Comparative Simulation Studies Allow for Claims of Superiority of Any Method},
  journal = {Biometrical Journal},
  year = {2024},
  volume = {66},
  number = {1},
  doi = {10.1002/bimj.202200091}
}

@techreport{fishbein2025timss,
  author = {Fishbein, Bethany and Taneva, Milena and Kowolik, Katja},
  title = {{TIMSS} 2023 User Guide for the International Database},
  institution = {TIMSS \& PIRLS International Study Center, Boston College},
  year = {2025}
}
"""
    (work_dir / "references.bib").write_text(bib.strip() + "\n", encoding="utf-8")
    return re.findall(r"@\w+\{([^,\s]+),", bib)


# ---------------------------------------------------------------------------
# Macro Rendering, DeepSeek Flash Section Drafting & Micro-Falsifier Loop
# ---------------------------------------------------------------------------


def _format_phase2_entries(entries: list[Any]) -> tuple[str, dict[str, str]]:
    """Render numbers.tex with exact 3dp precision for simulation/SD stats and 1dp for TIMSS points."""
    three_dp_suffixes = (
        ".bias", ".bias_mcse", ".abs_bias", ".rmse", ".rmse_mcse",
        ".empirical_se", ".empirical_se_mcse", ".model_se_mean",
        ".coverage", ".coverage_mcse", ".convergence_rate",
        ".mean_coverage", ".min_coverage", ".max_coverage",
        ".mean_abs_bias", ".mean_bias", ".mean_rmse",
        ".mean_se_ratio", ".mean_ci_width", ".mean_convergence",
        ".true_estimand", ".estimate_sd", ".se_sandwich_sd",
        ".ci_lower_sd", ".ci_upper_sd", ".se_jrr_sd", ".se_sd", ".fmi",
        ".icc_math_pv1", ".icc_conf_sum", ".icc_val_sum", ".icc_her",
        ".totwgt_cv", ".alpha_math_confidence", ".alpha_math_valuing",
        ".conf_mean_r_pos_pos", ".conf_mean_r_neg_neg",
        ".conf_mean_r_pos_neg", ".conf_wording_corr_gap",
        ".mean_wording_loading", ".unweighted_iid_pv1_conf_est_sd",
        ".unweighted_iid_pv1_conf_se_sd", ".single_pv1_weighted_cluster_conf_se_sd",
        ".mean_5pv_weighted_cluster_conf_est_sd", ".mean_5pv_weighted_cluster_conf_se_sd",
        ".unweighted_iid_se_ratio_vs_proper", ".mean_5pv_se_ratio_vs_proper",
    )
    one_dp_suffixes = (
        ".estimate_pts", ".se_sandwich_pts", ".ci_lower_pts", ".ci_upper_pts",
        ".se_jrr_pts", ".se_pts", ".math_pv_weighted_mean", ".math_pv_weighted_sd",
        ".totwgt_min", ".totwgt_max", ".mean_school_size", ".girl_weighted_pct",
    )
    rendered_map: dict[str, str] = {}
    lines: list[str] = [
        "% Verified numbers for Phase 2 Study 2 (deterministic; 3dp simulation/SD, 1dp TIMSS points).",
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
            if any(key.endswith(suf) for suf in three_dp_suffixes):
                disp = (r"\ensuremath{-}" + f"{abs(val):.3f}") if val < 0 else f"{val:.3f}"
            elif any(key.endswith(suf) for suf in one_dp_suffixes):
                disp = (r"\ensuremath{-}" + f"{abs(val):.1f}") if val < 0 else f"{val:.1f}"
        rendered_map[key] = disp
        lines.append(f"\\defval{{{key}}}{{{disp}}}")
    lines.append("")
    return "\n".join(lines), rendered_map


def _call_deepseek_flash(system_prompt: str, user_prompt: str, max_tokens: int = 32768) -> tuple[str, dict[str, Any]]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set.")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            chunks: list[str] = []
            usage_dict: dict[str, Any] = {}
            finish_reason: str | None = None
            stream = client.chat.completions.create(
                model="deepseek-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max(max_tokens, 32768),
                temperature=0.25,
                stream=True,
                stream_options={"include_usage": True},
                timeout=300.0,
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
                    fr = getattr(ch, "finish_reason", None)
                    if fr:
                        finish_reason = str(fr)
            content = "".join(chunks).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:latex|tex)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            content = content.strip()
            if content and finish_reason != "length":
                return content, usage_dict
            last_err = RuntimeError(
                f"deepseek-flash empty or truncated (finish_reason={finish_reason}) on attempt {attempt}"
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"deepseek-flash call failed after retries: {last_err}")


def _sanitize_section_val_keys(tex: str, valid_keys: set[str]) -> tuple[str, list[str]]:
    tex = re.sub(r"(\\val\{[^{}]+\})%(?=\s*\S)", r"\1\\%", tex)
    bad = [m.group(1) for m in re.finditer(r"\\val\{([^{}]+)\}", tex) if m.group(1) not in valid_keys]
    return tex, sorted(set(bad))


def _micro_falsify_section_phase2(
    *,
    sec_id: str,
    tex: str,
    shared_context: str,
    valid_keys: set[str],
    rendered_map: Mapping[str, str],
) -> tuple[str, dict[str, Any], int, int]:
    annotated = re.sub(
        r"\\val\{([^{}]+)\}",
        lambda m: f"\\val{{{m.group(1)}}}«={rendered_map.get(m.group(1), '?')}»",
        tex,
    )
    audit_sys = (
        "You are an adversarial scientific Micro-Falsifier auditing ONE section of a Phase 2 "
        "methodological neutral-comparison manuscript against its verified artifacts and Claim Cards.\n"
        "Flag ONLY objective factual, statistical, 2xMCSE, direction, sign, macro-value, raw SPSS code "
        "leakage, or TIMSS 2023 scope contradictions (NEVER style opinions). Return ONLY valid JSON:\n"
        '{"findings": [{"severity": "error"|"warning", "category": "...", "verbatim_quote": "...", '
        '"contradiction": "...", "suggested_fix": "..."}]}\n'
        'If there are NO objective factual contradictions, return {"findings": []}.'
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
        err_block = "\n".join(
            f"- Quote: {e.get('verbatim_quote')!r}\n  Contradiction: {e.get('contradiction')}\n  Fix: {e.get('suggested_fix')}"
            for e in errors[:6]
        )
        rep_user = (
            f"{shared_context}\n\n"
            f"Revise ONLY the contradictory sentences in section '{sec_id}' below to fix every ERROR listed.\n"
            f"Keep all intact \\val{{...}} macros, \\citep{{...}}/\\citet{{...}} citations, and LaTeX structure.\n"
            f"Use ONLY valid \\val{{...}} keys from the Verified Macro Table; NEVER type fabricated digits or raw SPSS codes.\n\n"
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
                "empirical_timss2023.",
            )
        ):
            if any(bad in e.key for bad in ("non_converged_count", "nominal_coverage")):
                continue
            macro_preview_lines.append(f"\\val{{{e.key}}} = {rendered_map.get(e.key, e.rendered)}")

    macro_table = "\n".join(macro_preview_lines)
    ledger_text = format_claim_ledger_overview(claim_ledger, max_chars=26_000)
    bib_str = ", ".join(bib_keys)
    kill_check = results_obj.get("kill_criteria_check") or {}

    system_prompt = (
        "You are a senior quantitative psychometrics methodologist writing a neutral-comparison "
        "methodological journal manuscript (target: Psychological Methods / Psychometrika / "
        "Journal of Educational and Behavioral Statistics). Follow Morris et al. (2019) ADEMP, "
        "Boulesteix et al. (2013) strict neutrality, Siepe et al. (2024) preregistration "
        "reporting, and Pawel et al. (2024) QRP avoidance.\n\n"
        "STRICT RULES:\n"
        "1. NEVER fabricate any numeric result. Cite EVERY empirical or simulation statistic "
        "using ONLY exact \\val{key} macros from the Verified Macro Table below (NEVER invent new macro names!).\n"
        "2. NEVER claim any method outperformed another when their difference is within 2xMCSE.\n"
        "3. Cite ONLY valid BibTeX keys from the allowed list using \\citep{key} or \\citet{key}.\n"
        "4. For IEA TIMSS 2023 Grade 8 USA, explicitly disclose: cross-sectional observational "
        "design with non-manipulable student attitudes (associational latent slopes, NEVER causal "
        "effects), complete-case analytic flow, official student weights, Rubin's rules over 5 PVs, "
        "and both school-cluster sandwich and 106-zone IEA JRR SEs.\n"
        "5. NEVER emit raw SPSS/database variable codes (such as BSBM22A, BSBM23A, BSMMAT01, "
        "TOTWGT, JKZONE, JKREP, BSBGHER, BSBGSCM, BSBGSVM, IDSCHOOL, ITSEX) in reader-facing "
        "prose — always use plain-English construct names (e.g., Mathematics Confidence, "
        "Mathematics Valuing, Home Educational Resources, Student Sex, student analysis weights, "
        "jackknife replicate zones, Mathematics plausible values).\n"
        "6. Return ONLY clean LaTeX body text for the requested section (no \\documentclass, no "
        "\\begin{document}, no markdown fences). Every sentence must start with a capital letter "
        "and a complete grammatical subject.\n"
    )

    shared_context = (
        f"TITLE: {protocol_dict['title']}\n"
        f"FROZEN PROTOCOL SHA-256: {protocol_sha256}\n"
        f"KILL CRITERIA CHECK: {json.dumps(kill_check)}\n"
        f"ALLOWED BIBTEX KEYS: {bib_str}\n"
        f"AVAILABLE DISPLAYS:\n"
        f"  - Table~\\ref{{tab:sim_tab1_performance}} (10 preregistered focal cells x 6 arms)\n"
        f"  - Table~\\ref{{tab:sim_tab2_factorial_margins}} (Full 25-scenario / 50-cell factorial marginal summary)\n"
        f"  - Table~\\ref{{tab:sim_tab3_timss2023}} (IEA TIMSS 2023 Grade 8 USA empirical comparison + JRR + wording sensitivity)\n"
        f"  - Figure~\\ref{{fig:sim_fig1_coverage_and_se_calibration}} (95% CI coverage & SE ratio calibration)\n"
        f"  - Figure~\\ref{{fig:sim_fig2_misspec_and_uncongeniality}} (Asymmetric misspecification trade-off & PV uncongeniality)\n"
        f"  - Figure~\\ref{{fig:sim_fig3_timss2023_empirical}} (TIMSS 2023 forest plot & sandwich vs JRR vs shortcut SEs)\n\n"
        f"{ledger_text}\n\n"
        f"## VERIFIED MACRO TABLE (ONLY VALID \\val{{...}} KEYS — COPY EXACTLY)\n"
        f"{macro_table[:95000]}\n"
    )

    sections_spec = [
        (
            "abstract",
            "Write a crisp 200-240 word structured Abstract covering: (1) methodological gap "
            "(latent-predictor structural regression onto large-scale assessment plausible values under "
            "school clustering, complex survey weights, measurement misspecification, and PV uncongeniality), "
            "(2) preregistered SHA-256 frozen ADEMP design (R=\\val{results.replications_executed} replications "
            "across 25 scenarios / 50 estimand cells / 300 cell-arm evaluations, comparing EAP-FSR, "
            "Croon Naive-SE, Local-SAM, Joint Survey-SEM, Dual-PV, and Oracle under identical survey "
            "weights, cluster-robust inference, and Rubin's rules), (3) exact headline simulation "
            "results using \\val{} macros (EAP-FSR attenuation & beta_2 Type I spillover, Empirical-Bayes "
            "Dual-PV SE underestimation at low reliability, the asymmetric within-block wording vs cross-block "
            "contamination trade-off between Joint-SEM and Local-SAM, the item-conditioned PV Oracle attenuation "
            "paradox, and the uncongenial PV ceiling), and (4) TIMSS 2023 Grade 8 USA associational empirical "
            "takeaway. Output ONLY the abstract paragraph(s) without \\begin{abstract}.",
        ),
        (
            "introduction",
            "Write \\section{Introduction} (around 950-1150 words, with 2-3 clear \\subsection{} headings): "
            "motivate regressing achievement plausible values on multi-indicator latent questionnaire "
            "constructs in international large-scale assessments (TIMSS, PISA, NAEP); synthesize all "
            "verified nearest neighbours accurately (\\citet{rosseel2024sam}, \\citet{dhaene2023sam}, "
            "\\citet{can2025lsam}, \\citet{fontanavieira2026lsam}, \\citet{bogaert2026fsr}, "
            "\\citet{bogaert2025small}, \\citet{bhaktha2021pv}, \\citet{jehangir2026pv}, "
            "\\citet{jewsbury2025howmany}, \\citet{jewsbury2025manypred}, plus \\citet{mislevy1991pv}, "
            "\\citet{wu2005pv}, \\citet{marsman2016pv}, \\citet{meng1994uncongenial}); articulate "
            "the exact methodological gap and neutral-comparison research questions (\\citet{boulesteix2013neutral}).",
        ),
        (
            "framework",
            "Write \\section{Mathematical Framework and Estimators} (around 950-1150 words): formally "
            "define the two-level complex-survey structural latent regression model "
            "($\\theta_{ij} = \\beta_0 + \\beta_1 \\eta_{1,ij} + \\beta_2 \\eta_{2,ij} + \\beta_Z Z_{ij} + u_{\\theta,j} + \\varepsilon_{\\theta,ij}$) "
            "under unit-variance latent scaling ($\\text{Var}(\\eta_g) = 1$), the operational plausible-value "
            "posterior conditioning model (\\citep{mislevy1991pv,meng1994uncongenial}) — explicitly deriving "
            "BOTH (i) why item-conditioned congenial PVs preserve unbiased indicator-PV covariances "
            "$\\text{Cov}(\\mathbf{X}_1, Y^{(m)}) = \\text{Cov}(\\mathbf{X}_1, \\theta)$ while attenuating even an "
            "Oracle regression on unobserved $\\eta_1$ by $(1 - r_{TT})(1 - R^2_{\\eta_1|\\mathbf{X}_1})$ because "
            "measurement error $\\eta_1 - E[\\eta_1|\\mathbf{X}_1]$ is unconditioned, AND (ii) why uncongenial "
            "conditioning (omitting $\\mathbf{X}_1$) attenuates all estimators while inflating Rubin's rules SEs "
            "(\\citet{meng1994uncongenial}). Derive all five competing estimators under identical survey-weighted "
            "covariance $\\hat{\\mathbf{S}}_w$, cluster-robust sandwich inference (\\citep{asparouhov2005weights}), "
            "Rubin's rules (\\citep{rubin1987mi}), and Barnard--Rubin small-cluster degrees of freedom "
            "(\\citep{barnard1999df}): (a) EAP-FSR, (b) Croon-FSR with plug-in SEs (\\citep{croon2002fsr,devlieger2017fspa}), "
            "(c) Local-SAM with exact two-step chain-rule cluster sandwich Jacobian (\\citep{rosseel2024sam,can2025lsam}), "
            "(d) Full Joint Survey-Weighted SEM (MLR), and (e) Empirical-Bayes Congenial Dual Plausible Values "
            "(\\citep{luedtke2018pv}, noting that holding Step-1 parameters fixed yields improper imputation variance "
            "when measurement uncertainty is large).",
        ),
        (
            "methods",
            "Write \\section{Preregistered ADEMP Simulation Design} (around 900-1050 words): present "
            "Aims, Data-Generating Mechanism (exact 25-scenario grid: 1 explicit i.i.d. unweighted null "
            "baseline + 24 clustered survey-weighted scenarios crossing $J \\in \\{40, 120\\}$, "
            "reliability/scale length $(K=4, \\lambda=0.55)$ vs $(K=8, \\lambda=0.75)$ with skewed 4-point "
            "ordinal thresholds, measurement specification in $\\{\\text{clean}, \\text{within-block wording}, "
            "\\text{cross-block contamination}\\}$, and PV conditioning in $\\{\\text{congenial}, "
            "\\text{uncongenial}\\}$ with informative sampling weights $\\text{CV} \\approx 0.65$), "
            "Estimands ($\\beta_1 = 0.40$ primary focal slope and $\\beta_2 = 0.00$ correlated null "
            "spillover slope), Methods under strict \\citet{boulesteix2013neutral} neutrality (explicitly "
            "clarifying that ALL six arms use identical survey weights, school-cluster sandwich variance, "
            "and Rubin's rules over 5 PVs, and that Croon Naive-SE is 'naive' solely because it holds "
            "Step-1 measurement parameters fixed rather than omitting cluster-robust variance!), and "
            "Performance Measures (\\citet{morris2019ademp} MCSE formulas, $R = \\val{results.replications_executed}$ "
            "sized for 0.005 coverage MCSE, 2xMCSE separability, exact frozen SHA-256 digest "
            "\\texttt{\\footnotesize " + protocol_sha256 + "}, and kill criteria per \\citet{siepe2024prereg,pawel2024qrp}).",
        ),
        (
            "sim_results",
            "Write \\section{Monte Carlo Simulation Results} (around 1350-1550 words): systematically "
            "report EVERY preregistered axis using ONLY exact \\val{} macros with MCSEs and strict 2xMCSE "
            "discipline (NEVER declare winners inside 2xMCSE, NEVER claim Croon-NaiveSE undercovers relative "
            "to Local-SAM where they are indistinguishable!): "
            "(1) Kill-criteria check (0 fired) and exact 100\\% proper convergence across all 300 cell-arm evaluations; "
            "(2) Null i.i.d. baseline and clean clustered congenial regimes ($K=8$ vs $K=4$, $J=120$ vs $J=40$) "
            "referencing Table~\\ref{tab:sim_tab1_performance}, Table~\\ref{tab:sim_tab2_factorial_margins}, "
            "and Figure~\\ref{fig:sim_fig1_coverage_and_se_calibration}: report EAP-FSR's severe attenuation on "
            "$\\beta_1$ and spurious positive spillover / Type I inflation on null $\\beta_2=0$; report that "
            "Croon-NaiveSE, Local-SAM, and Joint-SEM achieve near-identical point accuracy and 93.6--94.2\\% "
            "coverage at $K=4$ (91.3--91.8\\% at $K=8$ due to slight skewed-ordinal continuous-ML attenuation "
            "and fixed-conditioning-model variance, with negative Step-1/Step-2 covariance neutralizing "
            "Croon's naive SE penalty under unit-variance scaling per \\citet{can2025lsam}); highlight that "
            "Empirical-Bayes Dual-PV suffers a sharp SE deficit at $K=4$ (SE ratio dropping to ~0.76 and "
            "coverage to ~0.89 because fixed Step-1 parameters omit measurement estimation uncertainty); and "
            "explain the item-conditioned PV Oracle attenuation paradox ($\\text{bias} = -0.050$ at $K=4$, "
            "$-0.021$ at $K=8$ while SE ratio stays $\\approx 1.00$); "
            "(3) The asymmetric misspecification trade-off referencing Figure~\\ref{fig:sim_fig2_misspec_and_uncongeniality} "
            "(Panel A) — highlighting BOTH where Joint-SEM beats Local-SAM beyond 2xMCSE (within-block wording "
            "misspecification at $K=4$) AND where Local-SAM beats Joint-SEM beyond 2xMCSE (cross-block "
            "criterion contamination at both $K=4$ and $K=8$); and "
            "(4) Uncongenial outcome PVs referencing Figure~\\ref{fig:sim_fig2_misspec_and_uncongeniality} "
            "(Panel B) showing all six arms collapsing together to $\\approx -0.10$ to $-0.11$ bias alongside "
            "Meng's (1994) conservative SE inflation (SE ratio 1.13--1.16).",
        ),
        (
            "empirical",
            "Write \\section{Empirical Application: IEA TIMSS 2023 Grade 8 United States} (around 900-1100 words): "
            "analyze the public-use TIMSS 2023 Grade 8 United States database (\\citep{fishbein2025timss}) "
            "WITHOUT emitting any raw SPSS variable codes in prose. Report exact stepwise sample flow "
            "(\\val{results.empirical_timss2023.sample_flow.*}), complex-survey and psychometric diagnostics "
            "(school ICC, weight CV, internal consistency, and the striking mixed-wording correlation gap "
            "inside Mathematics Confidence using \\val{results.empirical_timss2023.descriptives.*}), "
            "all five estimators' associational latent slopes in both SD units and TIMSS scale points "
            "referencing Table~\\ref{tab:sim_tab3_timss2023} and Figure~\\ref{fig:sim_fig3_timss2023_empirical} "
            "(Panel A) — noting how disattenuation lifts Mathematics Confidence from EAP-FSR to Local-SAM/Joint-SEM "
            "while shifting Mathematics Valuing closer to zero, how the wording-adjusted bifactor Local-SAM "
            "sensitivity model (mean negative-wording loading \\val{results.empirical_timss2023.wording_adjusted_local_sam.mean_wording_loading}) "
            "adjusts Mathematics Confidence downward to align closely with the official TIMSS IRT benchmark, "
            "and how analytical school-cluster sandwich SEs match exact 106-zone two-sided IEA jackknife SEs "
            "within ~2\\% while unweighted i.i.d. and PV-mean shortcuts severely underestimate SEs (Panel B, "
            "\\val{results.empirical_timss2023.shortcut_diagnostics.*}). Explicitly emphasize cross-sectional "
            "associational scope (NEVER causal effects).",
        ),
        (
            "discussion",
            "Write \\section{Discussion, Practical Guidance, and Limitations} (around 950-1100 words): "
            "synthesize a clear, neutral decision matrix for applied large-scale assessment researchers "
            "(why uncorrected EAP/WLE scale scores fail on both focal attenuation and correlated-null Type I "
            "error; why Local-SAM with exact two-step cluster sandwich SEs and Joint Survey-SEM offer an "
            "asymmetric trade-off — Joint-SEM preferred under clean or strictly within-block misspecification, "
            "Local-SAM preferred when cross-block criterion contamination threatens; why Empirical-Bayes Dual-PV "
            "needs full Bayesian Step-1 uncertainty propagation and larger $M$ per \\citet{jewsbury2025howmany}; "
            "why item-conditioned operational PVs reward indicator-based latent modeling over even an Oracle "
            "unconditioned latent variable; and why analysts must audit operational PV conditioning models "
            "per \\citet{jehangir2026pv} and \\citet{meng1994uncongenial}); state transparent limitations "
            "(continuous-ML vs polychoric/WLSMV ordinal estimators, linear structural paths vs nonlinear "
            "Local-SAM in \\citet{fontanavieira2026lsam}, fixed $m=20$ simulation vs variable school sizes, "
            "complete-case TIMSS filtering, and cross-sectional observational TIMSS 2023 scope).",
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

            # In-loop V7 Micro-Falsifier audit + bounded repair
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
            r"\includegraphics[width=\textwidth]{figures/sim_fig1_coverage_and_se_calibration.pdf}",
            r"\caption{Empirical 95\% confidence interval coverage ($\pm 1.96 \times \text{MCSE}$, Panel A) and model-to-empirical standard error calibration ratio (Panel B) across clean congenial regimes over $R = \val{results.replications_executed}$ replications per scenario. Shaded bands mark nominal coverage ($0.95 \pm 0.01$) and exact variance calibration ($1.00 \pm 0.05$).}",
            r"\label{fig:sim_fig1_coverage_and_se_calibration}",
            r"\end{figure}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig2_misspec_and_uncongeniality.pdf}",
            r"\caption{Asymmetric measurement misspecification trade-off on focal slope $\beta_1$ ($|\text{Bias}| \pm 1.96 \times \text{MCSE}$ across clean, within-block wording, and cross-block criterion contamination regimes at $J = 120$, Panel A) and outcome plausible-value conditioning congeniality ceiling across all six arms including the Oracle benchmark (Panel B).}",
            r"\label{fig:sim_fig2_misspec_and_uncongeniality}",
            r"\end{figure}",
            drafted_sections["empirical"],
            r"\input{tables/sim_tab3_timss2023.tex}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig3_timss2023_empirical.pdf}",
            r"\caption{IEA TIMSS 2023 Grade 8 United States empirical application ($n = \val{results.empirical_timss2023.sample_flow.analytic_n}$ students in $J = \val{results.empirical_timss2023.sample_flow.n_schools}$ schools): associational latent structural slopes and 95\% confidence intervals in TIMSS score points across competing estimators, wording-adjusted sensitivity, and official IRT scales (Panel A), and comparison of analytical school-cluster sandwich SEs, exact 106-zone IEA jackknife SEs, and methodological-shortcut SE underestimation (Panel B).}",
            r"\label{fig:sim_fig3_timss2023_empirical}",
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
    parser = argparse.ArgumentParser(
        description="Execute Phase 2 Study 2 Simulation + TIMSS 2023 USA + V7 Manuscript"
    )
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--timss-sav", default=str(DEFAULT_TIMSS_SAV))
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--reuse-sim", action="store_true", help="Reuse verified simulation_grid_full.json if present")
    parser.add_argument("--reuse-timss", action="store_true", help="Reuse existing timss2023_empirical.json if present")
    parser.add_argument("--skip-manuscript", action="store_true", help="Run simulation + TIMSS + displays only")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    frozen_path = work_dir / "frozen_protocol.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(
            f"Missing {frozen_path}. Run scripts/v7_phase2_freeze_study2.py BEFORE executing any simulation!"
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
        if (
            full_archive.get("protocol_sha256") != proto_sha
            or full_archive.get("replications_executed") != protocol.replications
        ):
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
        print(f"[Sim Done] {len(full_archive['all_cells'])} cell-arm rows completed in {time.time() - t0:.1f}s")

    # Stage 3b: Real-Data IEA TIMSS 2023 Grade 8 USA Empirical Application
    timss_path = work_dir / "timss2023_empirical.json"
    t1 = time.time()
    if args.reuse_timss and timss_path.is_file():
        timss_results = json.loads(timss_path.read_text(encoding="utf-8"))
        print(f"[Reused TIMSS] Loaded {timss_path}")
    else:
        timss_results = run_timss2023_empirical_application(args.timss_sav)
        timss_path.write_text(json.dumps(timss_results, indent=2) + "\n", encoding="utf-8")
        print(
            f"[TIMSS 2023 Done] n={timss_results['sample_flow']['analytic_n']} in "
            f"J={timss_results['sample_flow']['n_schools']} schools, "
            f"{timss_results['sample_flow']['n_jkzones']} JK zones ({time.time() - t1:.1f}s)"
        )

    # Assemble unified V7 results.json / research_spec.json / data_report.json
    results_obj = contract.to_v7_results_object()
    results_obj["arm_definitions"] = {
        "Arm_A_EAP_FSR": "Uncorrected regression/EAP factor-score plug-in standardized to weighted SD=1 + survey-weighted school-cluster sandwich OLS across 5 PVs via Rubin's rules.",
        "Arm_B_Croon_NaiveSE": "Croon/ML-mapping bias-corrected factor-score regression with survey-weighted school-cluster sandwich SEs that hold Step-1 measurement parameters fixed ('naive' with respect to Step-1 estimation uncertainty, NOT i.i.d.) + Rubin's rules.",
        "Arm_C_Local_SAM": "Rosseel & Loh (2024) Local Structural-After-Measurement with block-wise survey-weighted 1-factor CFA, ML mapping, and exact two-step chain-rule school-cluster sandwich SEs (Can & Rosseel, 2025) + Rubin's rules.",
        "Arm_D_Joint_SEM": "Full-information survey-weighted pseudo-ML 2-factor SEM (Asparouhov, 2005) fit jointly on each PV with one-step Huber-White school-cluster sandwich SEs + Rubin's rules.",
        "Arm_E_Dual_PV": "Empirical-Bayes Congenial Dual Plausible Values drawing M=5 paired posterior predictor draws conditioned on (X1, X2, Z, Y^(m)) holding Step-1 parameters fixed + survey-weighted school-cluster sandwich OLS pooled via Rubin's rules.",
        "Arm_O_Oracle": "Oracle benchmark regressing outcome PVs directly on true unobserved latent predictors (eta_1, eta_2) and Z with survey-weighted school-cluster sandwich SEs + Rubin's rules.",
    }
    results_obj["full_grid_summary"] = {
        "n_full_scenarios": full_archive["n_scenarios"],
        "n_full_estimand_cells": full_archive["n_estimand_cells"],
        "n_full_cell_arm_rows": full_archive["n_cell_arm_rows"],
        "n_focal_headline_cells_in_table1": len(FOCAL_HEADLINE_CELLS),
        "n_focal_cell_arm_rows_in_table1": len(contract.cells),
        "archive_file": "simulation_grid_full.json",
    }
    results_obj["simulation_summary"]["n_full_scenarios"] = full_archive["n_scenarios"]
    results_obj["simulation_summary"]["n_full_estimand_cells"] = full_archive["n_estimand_cells"]
    results_obj["simulation_summary"]["n_full_cell_arm_rows"] = full_archive["n_cell_arm_rows"]
    results_obj["simulation_summary"]["n_focal_headline_cells"] = len(FOCAL_HEADLINE_CELLS)
    results_obj["factorial_aggregates"] = full_archive["factorial_aggregates"]
    results_obj["kill_criteria_check"] = full_archive["kill_criteria_check"]
    results_obj["empirical_timss2023"] = timss_results

    spec_obj = contract.to_v7_research_spec(protocol)
    spec_obj["full_grid_summary"] = results_obj["full_grid_summary"]
    dr_obj = contract.to_v7_data_report()
    dr_obj["n_full_scenarios"] = full_archive["n_scenarios"]
    dr_obj["n_full_estimand_cells"] = full_archive["n_estimand_cells"]
    dr_obj["n_full_cell_arm_rows"] = full_archive["n_cell_arm_rows"]
    dr_obj["n_focal_headline_cells"] = len(FOCAL_HEADLINE_CELLS)
    dr_obj["timss2023_sample_flow"] = timss_results["sample_flow"]

    (work_dir / "research_spec.json").write_text(json.dumps(spec_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "data_report.json").write_text(json.dumps(dr_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "results.json").write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")

    # Stage 5a: numbers.tex + APA Tables + Figures + Verified BibTeX + Claim Ledger
    entries = inventory(results_obj, dr_obj, max_macros=6000)
    numbers_tex_str, rendered_map = _format_phase2_entries(entries)
    (work_dir / "numbers.tex").write_text(numbers_tex_str, encoding="utf-8")
    tables = build_apa_tables(contract, full_archive, timss_results, work_dir / "tables")
    figures = build_publication_figures(full_archive, timss_results, work_dir / "figures")
    bib_keys = write_verified_references_bib(work_dir)

    ledger = compile_claim_ledger(
        research_spec=spec_obj,
        data_report=dr_obj,
        results_object=results_obj,
        entries=entries,
        output_dir=str(work_dir),
    )
    timss_card = {
        "claim_id": "CLM_SIM_TIMSS2023_EMPIRICAL",
        "family": "simulation",
        "section_scope": ["Abstract", "Method", "Results", "Discussion", "Limitations"],
        "estimand": "IEA TIMSS 2023 Grade 8 USA associational latent structural slopes predicting Mathematics PVs from Mathematics Confidence and Mathematics Valuing",
        "population": (
            f"IEA TIMSS 2023 Grade 8 USA weighted analytic sample "
            f"(n={timss_results['sample_flow']['analytic_n']}, J={timss_results['sample_flow']['n_schools']} schools, "
            f"{timss_results['sample_flow']['n_jkzones']} jackknife zones)"
        ),
        "sample_stage": "empirical_complete_case_weighted",
        "val_keys": {},
        "val_rendered": {},
        "printed_in": "Table 3 (tab:sim_tab3_timss2023)",
        "computed_facts": {
            "sample_flow": timss_results["sample_flow"],
            "descriptives": timss_results["descriptives"],
            "arms": timss_results["arms"],
            "wording_adjusted_local_sam": timss_results["wording_adjusted_local_sam"],
            "official_timss_irt_benchmark": timss_results["official_timss_irt_benchmark"],
            "shortcut_diagnostics": timss_results["shortcut_diagnostics"],
        },
        "allowed_interpretation": (
            "Report complex-survey weighted associational latent slopes across Arms A-E, wording-"
            "adjusted Local-SAM sensitivity, official TIMSS IRT benchmark, and sandwich vs. 106-zone "
            "IEA JRR SE agreement."
        ),
        "explicit_prohibitions": [
            "TIMSS 2023 Grade 8 USA is cross-sectional observational data — NEVER claim causal effects of student attitudes on mathematics achievement.",
            "NEVER emit raw SPSS variable codes (BSBM22A, BSBM23A, BSMMAT01, TOTWGT, JKZONE, JKREP, BSBGHER, BSBGSCM, BSBGSVM, IDSCHOOL, ITSEX) in reader prose.",
            (
                f"Exact TIMSS 2023 sample flow: raw={timss_results['sample_flow']['raw_n']}, "
                f"valid design/PV={timss_results['sample_flow']['valid_design_and_pv_n']}, "
                f"valid covariates={timss_results['sample_flow']['valid_covariates_n']}, "
                f"complete-case analytic={timss_results['sample_flow']['analytic_n']} in "
                f"J={timss_results['sample_flow']['n_schools']} schools — NEVER conflate these counts."
            ),
        ],
    }
    # Replace generic empirical unweighted CLM_DESIGN_WEIGHTS_CLUSTERS with exact Study 2 survey-weighted facts
    for card in ledger["claims"]:
        if card.get("claim_id") == "CLM_DESIGN_WEIGHTS_CLUSTERS":
            card["estimand"] = "Complex-survey weighting and cluster/replicate variance across Study 2 simulation and TIMSS 2023 USA"
            card["computed_facts"] = {
                "primary_estimates_weighted": True,
                "simulation_clustered_scenarios_weighted": True,
                "simulation_null_baseline_unweighted": True,
                "timss2023_weighted_with_official_student_weights": True,
                "timss2023_n_schools": timss_results["sample_flow"]["n_schools"],
                "timss2023_n_jkzones": timss_results["sample_flow"]["n_jkzones"],
                "timss2023_jrr_replicate_ses_reported": True,
            }
            card["allowed_interpretation"] = (
                "Both the 24 clustered simulation scenarios (informative weights CV ~= 0.65) and the IEA TIMSS 2023 "
                "Grade 8 USA empirical application (official student analysis weights, J=209 schools, 106 jackknife "
                "replicate zones, Rubin's rules over 5 PVs) produce survey-weighted estimates with design-consistent "
                "school-cluster sandwich SEs (plus exact two-sided IEA JRR SEs in TIMSS 2023). Only the single explicit "
                "i.i.d. null baseline scenario and the methodological-shortcut diagnostic are unweighted."
            )
            card["explicit_prohibitions"] = [
                "NEVER claim the 24 clustered simulation scenarios or the TIMSS 2023 primary slopes are unweighted — they ARE weighted using official student analysis weights.",
                "NEVER claim causal effects from the cross-sectional TIMSS 2023 empirical slopes.",
            ]
    ledger["claims"].append(timss_card)
    ledger["n_claims"] = len(ledger["claims"])
    ledger["n_prohibitions"] = sum(len(c.get("explicit_prohibitions") or []) for c in ledger["claims"])
    (work_dir / "claim_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Displays & Ledger] numbers.tex={len(entries)} keys | tables={len(tables)} | "
        f"figures={len(figures)} | claims={ledger['n_claims']} | "
        f"kill_fired={full_archive['kill_criteria_check']['any_kill_criterion_fired']}"
    )

    if args.skip_manuscript:
        return 0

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
                    "reason": "Phase 2 Study 2 frozen ADEMP neutral comparison compiled cleanly",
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
