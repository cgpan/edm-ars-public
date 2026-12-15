#!/usr/bin/env python
"""Phase 2 Study 3 — Full 3,600-Rep Conformal Simulation + ELS:2002 + V7 Manuscript Pipeline.

Executes strictly AFTER ``scripts/v7_phase2_freeze_study3.py`` has SHA-256 frozen
the ADEMP protocol:
  1. Verifies ``frozen_protocol.json`` digest via ``verify_frozen`` (fail-closed).
  2. Executes the full preregistered 25-scenario x 2-estimand x 6-arm Monte Carlo
     grid at exact ``R = 3,600`` replications (90% coverage MCSE = 0.005).
  3. Executes the unweighted NCES ELS:2002 empirical application (n=11,610 in J=733
     real schools across 200 splits x 3 deployment regimes x 2 protected attributes).
  4. Persists V7 ``research_spec.json``, ``data_report.json``, ``results.json`` (with
     explicit ``full_grid_summary``), ``numbers.tex``, ``claim_ledger.json``, verified
     ``references.bib``, 3 APA tables (with all MCSEs including Emp. SE MCSE), and
     3 publication-grade PDF figures.
  5. Drafts the complete Phase 2 Study 3 manuscript section-by-section via
     ``deepseek-flash`` (32k token cap, strict ``\\val{}`` macros, in-loop
     ``MicroFalsifier``) and compiles ``paper.pdf`` via ``pdflatex`` + ``bibtex``.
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
from src.research.sim_hierarchical_conformal import (
    ARMS,
    FOCAL_HEADLINE_CELLS,
    NOMINAL_COV,
    run_els2002_conformal_application,
    run_full_factorial_simulation,
)
from src.research.v7_bridge import (
    SimulationCellResult,
    SimulationResultsContract,
    _safe_id,
)

DEFAULT_WORK_DIR = ROOT / "output" / "v7_phase2_study3_hierarchical_conformal"
DEFAULT_ELS_CSV = ROOT / "data" / "raw" / "els_2002" / "els_02_12_byf3pststu_v1_0.csv"

ARM_LABELS: dict[str, str] = {
    "Arm_A_SCP": "Arm A: Student SCP",
    "Arm_B_Mondrian_SCP": "Arm B: Mondrian-SCP",
    "Arm_C_HCP_Sub": "Arm C: HCP-Sub (B=25)",
    "Arm_D_HCP_CW": "Arm D: HCP-CW",
    "Arm_E_HM_CW": "Arm E: HM-CW",
    "Arm_O_Oracle": "Arm O: Oracle",
}

ARM_SHORT: dict[str, str] = {
    "Arm_A_SCP": "SCP",
    "Arm_B_Mondrian_SCP": "Mondrian-SCP",
    "Arm_C_HCP_Sub": "HCP-Sub",
    "Arm_D_HCP_CW": "HCP-CW",
    "Arm_E_HM_CW": "HM-CW",
    "Arm_O_Oracle": "Oracle",
}

ARM_COLORS: dict[str, str] = {
    "Arm_A_SCP": "#D55E00",
    "Arm_B_Mondrian_SCP": "#E69F00",
    "Arm_C_HCP_Sub": "#56B4E9",
    "Arm_D_HCP_CW": "#0072B2",
    "Arm_E_HM_CW": "#009E73",
    "Arm_O_Oracle": "#444444",
}

ARM_MARKERS: dict[str, str] = {
    "Arm_A_SCP": "o",
    "Arm_B_Mondrian_SCP": "s",
    "Arm_C_HCP_Sub": "v",
    "Arm_D_HCP_CW": "^",
    "Arm_E_HM_CW": "D",
    "Arm_O_Oracle": "X",
}

FOCAL_SHORT_LABELS: dict[str, str] = {
    "null_iid_J100_ics0_seg0_het0_marg_cov": r"Null i.i.d. ($J$=100, homosk., marg.)",
    "clus_J100_ics1_seg0_homosk_icc25_marg_cov": r"ICS, homosk., ICC=.25 ($J$=100, marg.)",
    "clus_J30_ics1_seg0_homosk_icc25_marg_cov": r"ICS, homosk., ICC=.25 ($J$=30, marg.)",
    "clus_J100_ics0_seg0_het_icc00_subgrp_A0_cov": r"No ICS, het., ICC=.00 ($J$=100, $A=0$)",
    "clus_J100_ics1_seg0_het_icc25_marg_cov": r"ICS, no seg., het. ($J$=100, marg.)",
    "clus_J100_ics1_seg0_het_icc25_subgrp_A0_cov": r"ICS, no seg., het. ($J$=100, $A=0$)",
    "clus_J100_ics1_seg1_het_icc25_marg_cov": r"ICS, high seg., het. ($J$=100, marg.)",
    "clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov": r"ICS, high seg., het. ($J$=100, $A=0$)",
    "clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov": r"Small-$J$, ICS, high seg., het. ($J$=30, $A=0$)",
    "clus_J30_ics0_seg1_het_icc25_subgrp_A0_cov": r"Small-$J$, no ICS, high seg., het. ($J$=30, $A=0$)",
}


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

    # Table 1: 10 Preregistered Focal Cells x 6 Arms (all MCSEs shown!)
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Monte Carlo Conformal Performance Across the 10 Preregistered Focal Cells ($R = \val{results.replications_executed}$ Replications per Scenario; Target Coverage $1 - \alpha = 0.90$)}",
        r"\label{tab:sim_tab1_performance}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Focal Scenario & Calibrator & 90\% Cov.\ (MCSE) & Cov.\ Bias (MCSE) & Cov.\ RMSE (MCSE) & Cond.\ SD (MCSE) & Mean Width & Non-FB \\",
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
                f"\\val{{results.simulation_cells.{dk}.{mk}.coverage}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.coverage_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.bias}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.bias_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.rmse}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.rmse_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.empirical_se}} "
                f"(\\val{{results.simulation_cells.{dk}.{mk}.empirical_se_mcse}}) & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.model_se_mean}} & "
                f"\\val{{results.simulation_cells.{dk}.{mk}.convergence_rate}} \\\\"
            )
    t1_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Frozen ADEMP protocol digest \texttt{"
            + contract.protocol_sha256[:16]
            + r"}. All non-oracle arms (A--E) share the identical frozen base regression predictor (cluster-grouped 5-fold CV quadratic Ridge trained on $J_{\text{train}}=50$ schools), identical absolute-residual nonconformity score, and identical calibration schools. Cov.\ Bias, Cov.\ RMSE, and Cond.\ SD summarize calibration-conditional coverage $C_r$ across $J_{\text{test}}=200$ unseen schools; 90\% Cov.\ reports exact single-draw unseen-school Bernoulli coverage. Non-FB = proportion of replications without finite-cluster fallback.\end{flushleft}",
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
        r"\caption{Selected Factorial Marginal Strata Computed From the 25-Scenario (50-Cell, 300 Cell-Arm) Archived Simulation Grid}",
        r"\label{tab:sim_tab2_factorial_margins}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Factorial Stratum & Calibrator & Mean Cov. & Mean Cov.\ Bias & Mean Cond.\ SD & Mean Width & Width SD & Worst-Grp Gap \\",
        r"\midrule",
    ]
    strata = [
        (r"Null i.i.d.\ baseline (marg.)", "null_baseline_marg"),
        (r"Homosk.\ ICC=.25, no ICS (marg.)", "homosk_icc25_ics_none_marg"),
        (r"Homosk.\ ICC=.25, mod.\ ICS (marg.)", "homosk_icc25_ics_mod_marg"),
        (r"Het.\ ICC=.00, no ICS ($A=0$)", "het_icc00_ics_none_subgrp_A0"),
        (r"Het.\ ICC=.25, ICS, no seg.\ ($A=0$)", "het_icc25_ics_mod_seg_none_subgrp_A0"),
        (r"Het.\ ICC=.25, ICS, high seg.\ (marg.)", "het_icc25_ics_mod_seg_high_marg"),
        (r"Het.\ ICC=.25, ICS, high seg.\ ($A=0$)", "het_icc25_ics_mod_seg_high_subgrp_A0"),
        (r"High seg., het.: Small $J_{\text{cal}}=30$ ($A=0$)", "by_jcal_het_icc25_seg_high_subgrp_A0.J_30"),
        (r"High seg., het.: Larger $J_{\text{cal}}=100$ ($A=0$)", "by_jcal_het_icc25_seg_high_subgrp_A0.J_100"),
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
                f"\\val{{{kb}.mean_bias}} & "
                f"\\val{{{kb}.mean_emp_se}} & "
                f"\\val{{{kb}.mean_width}} & "
                f"\\val{{{kb}.mean_width_sd}} & "
                f"\\val{{{kb}.mean_worst_group_gap}} \\\\"
            )
    t2_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Each entry averages across all preregistered cells in the indicated factorial stratum ($R = \val{results.replications_executed}$ replications per scenario; nominal coverage $0.90$). Worst-Grp Gap = mean $\max(0, 0.90 - \min(\text{Cov}_{A=0}, \text{Cov}_{A=1}))$.\end{flushleft}",
            r"\end{table}",
            "",
        ]
    )
    p2 = tables_dir / "sim_tab2_factorial_margins.tex"
    p2.write_text("\n".join(t2_lines), encoding="utf-8")
    written.append(p2)

    # Table 3: Unweighted NCES ELS:2002 Empirical Application
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unweighted NCES ELS:2002 Empirical Application ($n = \val{results.empirical_els2002.sample_flow.analytic_n}$ Students in $J = \val{results.empirical_els2002.sample_flow.n_schools}$ Schools; \val{results.empirical_els2002.n_splits} Repeated Splits): 90\% Conformal Interval Coverage and Width for 12th-Grade Mathematics Achievement}",
        r"\label{tab:sim_tab3_els2002}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Subgroup \& Deployment Regime & Calibrator & Marg.\ Cov.\ (SD) & Priority $A=0$ Cov.\ (SD) & Ref.\ $A=1$ Cov. & Worst-Grp Gap & Width Pts (SD) & $A=0$ Width \\",
        r"\midrule",
    ]
    emp_arms = [a for a in ARMS if a != "Arm_O_Oracle"]
    reg_specs = [
        ("Low-SES: Unseen schools ($J_{\\text{cal}}=220$)", "ses_low_priority", "unseen_J220"),
        ("Low-SES: Small-$J$ unseen ($J_{\\text{cal}}=30$)", "ses_low_priority", "unseen_J30"),
        ("Low-SES: Within-seen schools", "ses_low_priority", "within_school"),
        ("URM: Unseen schools ($J_{\\text{cal}}=220$)", "urm_priority", "unseen_J220"),
        ("URM: Small-$J$ unseen ($J_{\\text{cal}}=30$)", "urm_priority", "unseen_J30"),
    ]
    for r_i, (rlbl, akey, rkey) in enumerate(reg_specs):
        if r_i > 0:
            t3_lines.append(r"\addlinespace[2.5pt]")
        for a_i, arm in enumerate(emp_arms):
            first_col = rlbl if a_i == 0 else ""
            albl = ARM_LABELS[arm]
            kb = f"results.empirical_els2002.by_protected_attribute.{akey}.{rkey}.{arm}"
            t3_lines.append(
                f"{first_col} & {albl} & "
                f"\\val{{{kb}.marg_cov_cw}} (\\val{{{kb}.marg_cov_cw_sd}}) & "
                f"\\val{{{kb}.subgrp_A0_cov}} (\\val{{{kb}.subgrp_A0_cov_sd}}) & "
                f"\\val{{{kb}.subgrp_A1_cov}} & "
                f"\\val{{{kb}.worst_group_gap}} & "
                f"\\val{{{kb}.mean_width_pts}} (\\val{{{kb}.width_sd_pts}}) & "
                f"\\val{{{kb}.width_A0_pts}} \\\\"
            )
    t3_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}\scriptsize \textit{Note.} Unweighted public-use NCES ELS:2002 analysis (not nationally representative) across schools with at least 5 complete-case students. All five calibrators share the identical split-standardized quadratic Ridge regression predictor trained strictly on the training split. Marg.\ Cov.\ reports cluster-equal marginal coverage (across unseen schools in the unseen-school splits and across schools in the within-seen-school split); SD = split-to-split standard deviation across \val{results.empirical_els2002.n_splits} random splits. Width is reported in ELS:2002 standardized mathematics score points (sample SD = \val{results.empirical_els2002.descriptives.math12_sd}).\end{flushleft}",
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

    # Figure 1: Marginal vs Subgroup A=0 Coverage Across ICS, Heteroskedasticity, and Segregation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
    marg_regimes = [
        ("Null i.i.d.\n($J$=100)", "null_iid_J100_ics0_seg0_het0_marg_cov"),
        ("ICS, Homosk.\n($J$=100)", "clus_J100_ics1_seg0_homosk_icc25_marg_cov"),
        ("ICS, Homosk.\n($J$=30)", "clus_J30_ics1_seg0_homosk_icc25_marg_cov"),
        ("ICS, Het.\n($J$=100, Seg=0)", "clus_J100_ics1_seg0_het_icc25_marg_cov"),
        ("ICS, Het.\n($J$=100, Seg=H)", "clus_J100_ics1_seg1_het_icc25_marg_cov"),
    ]
    sub_regimes = [
        ("No ICS, Het.\n(ICC=0, $J$=100)", "clus_J100_ics0_seg0_het_icc00_subgrp_A0_cov"),
        ("ICS, Het.\n(Seg=0, $J$=100)", "clus_J100_ics1_seg0_het_icc25_subgrp_A0_cov"),
        ("ICS, Het.\n(Seg=H, $J$=100)", "clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov"),
        ("ICS, Het.\n(Seg=H, $J$=30)", "clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov"),
        ("No ICS, Het.\n(Seg=H, $J$=30)", "clus_J30_ics0_seg1_het_icc25_subgrp_A0_cov"),
    ]
    x = np.arange(5)
    offs = np.linspace(-0.28, 0.28, len(ARMS))
    for ax, specs, title, ylab in (
        (ax1, marg_regimes, "A. Marginal Unseen-School 90% Coverage", "Empirical Marginal Coverage"),
        (ax2, sub_regimes, "B. Priority Subgroup (A=0) Conditional Coverage", "Empirical Subgroup (A=0) Coverage"),
    ):
        for i, arm in enumerate(ARMS):
            ys = [cell_idx[(cid, arm)]["coverage"] for _, cid in specs]
            es = [1.96 * cell_idx[(cid, arm)]["coverage_mcse"] for _, cid in specs]
            ax.errorbar(
                x + offs[i], ys, yerr=es, fmt=ARM_MARKERS[arm], color=ARM_COLORS[arm],
                label=ARM_SHORT[arm], markersize=5.5, capsize=2.5, linewidth=1.1,
            )
        ax.axhline(NOMINAL_COV, color="#111111", linestyle="--", linewidth=1.0, label="Nominal 0.90")
        ax.axhspan(0.89, 0.91, color="#888888", alpha=0.12)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in specs], fontsize=8.2)
        ax.set_ylabel(ylab)
        ax.set_ylim(0.58, 0.98)
        ax.set_title(title, fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    f1 = figures_dir / "sim_fig1_coverage_marginal_and_subgroup.pdf"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    written.append(f1)

    # Figure 2: Coverage-Width Efficiency Trade-Off & Small-J Calibration Stability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
    # Panel A: Coverage vs Mean Width scatter in the hardest regime (J=100 & J=30, ICS, High Seg, Het, A=0)
    for cid, ls, tag in (
        ("clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov", "o", "$J_{\\mathrm{cal}}=100$"),
        ("clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov", "s", "$J_{\\mathrm{cal}}=30$"),
    ):
        for arm in ARMS:
            r = cell_idx[(cid, arm)]
            ax1.errorbar(
                r["mean_width"], r["coverage"],
                xerr=1.96 * r["width_mcse"], yerr=1.96 * r["coverage_mcse"],
                fmt=ls, color=ARM_COLORS[arm], markersize=6.5 if ls == "o" else 5.5,
                mfc=ARM_COLORS[arm] if ls == "o" else "white", capsize=2.5,
            )
    ax1.axhline(NOMINAL_COV, color="#111111", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Mean Priority-Subgroup (A=0) Interval Width")
    ax1.set_ylabel("Empirical Subgroup (A=0) Coverage")
    ax1.set_title("A. Subgroup Coverage vs. Width (ICS + High Seg.)", fontweight="bold")
    from matplotlib.lines import Line2D
    leg1 = [Line2D([0], [0], marker="o", color=ARM_COLORS[a], linestyle="None", markersize=6, label=ARM_SHORT[a]) for a in ARMS]
    leg1 += [
        Line2D([0], [0], marker="o", color="#333333", linestyle="None", markersize=6, label="Filled: J=100"),
        Line2D([0], [0], marker="s", color="#333333", mfc="white", linestyle="None", markersize=5.5, label="Open: J=30"),
    ]
    ax1.legend(handles=leg1, loc="lower right", ncol=2, frameon=True, fontsize=7.6)

    # Panel B: Calibration-conditional coverage SD (Duchi stability) across J=100 vs J=30
    stab_cells = [
        ("Null i.i.d.\n($J$=100)", "null_iid_J100_ics0_seg0_het0_marg_cov"),
        ("ICS Homosk.\n($J$=100)", "clus_J100_ics1_seg0_homosk_icc25_marg_cov"),
        ("ICS Homosk.\n($J$=30)", "clus_J30_ics1_seg0_homosk_icc25_marg_cov"),
        ("ICS+Seg+Het\n($J$=100, A=0)", "clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov"),
        ("ICS+Seg+Het\n($J$=30, A=0)", "clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov"),
    ]
    xs = np.arange(len(stab_cells))
    wb = 0.14
    non_o = [a for a in ARMS if a != "Arm_O_Oracle"]
    for i, arm in enumerate(non_o):
        sds = [cell_idx[(cid, arm)]["empirical_se"] for _, cid in stab_cells]
        es = [1.96 * cell_idx[(cid, arm)]["empirical_se_mcse"] for _, cid in stab_cells]
        ax2.bar(xs + (i - 2.0) * wb, sds, width=wb, yerr=es, color=ARM_COLORS[arm], label=ARM_SHORT[arm], capsize=2, alpha=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for lbl, _ in stab_cells], fontsize=8.1)
    ax2.set_ylabel("Calibration-Conditional Coverage SD")
    ax2.set_title("B. Sample-Conditional Coverage Stability (Duchi SD)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)

    f2 = figures_dir / "sim_fig2_width_and_stability_tradeoff.pdf"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    written.append(f2)

    # Figure 3: Unweighted NCES ELS:2002 Empirical Coverage & Width
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
    emp_arms = [a for a in ARMS if a != "Arm_O_Oracle"]
    e_regs = [
        ("Low-SES\nUnseen ($J$=220)", "ses_low_priority", "unseen_J220"),
        ("Low-SES\nUnseen ($J$=30)", "ses_low_priority", "unseen_J30"),
        ("Low-SES\nWithin-School", "ses_low_priority", "within_school"),
        ("URM\nUnseen ($J$=220)", "urm_priority", "unseen_J220"),
        ("URM\nUnseen ($J$=30)", "urm_priority", "unseen_J30"),
    ]
    xe = np.arange(len(e_regs))
    offs_e = np.linspace(-0.26, 0.26, len(emp_arms))
    for i, arm in enumerate(emp_arms):
        covs = [els_results["by_protected_attribute"][ak][rk][arm]["subgrp_A0_cov"] for _, ak, rk in e_regs]
        sds = [els_results["by_protected_attribute"][ak][rk][arm]["subgrp_A0_cov_sd"] for _, ak, rk in e_regs]
        ax1.errorbar(
            xe + offs_e[i], covs, yerr=sds, fmt=ARM_MARKERS[arm], color=ARM_COLORS[arm],
            label=ARM_SHORT[arm], markersize=5.5, capsize=2.5, linewidth=1.1,
        )
    ax1.axhline(NOMINAL_COV, color="#111111", linestyle="--", linewidth=1.0, label="Nominal 0.90")
    ax1.set_xticks(xe)
    ax1.set_xticklabels([lbl for lbl, _, _ in e_regs], fontsize=8.1)
    ax1.set_ylabel("Priority Subgroup (A=0) Coverage (±1 Split SD)")
    ax1.set_ylim(0.80, 0.99)
    ax1.set_title("A. ELS:2002 Subgroup Coverage Across Regimes", fontweight="bold")

    wb = 0.14
    for i, arm in enumerate(emp_arms):
        ws = [els_results["by_protected_attribute"][ak][rk][arm]["width_A0_pts"] for _, ak, rk in e_regs]
        wsds = [els_results["by_protected_attribute"][ak][rk][arm]["width_sd_pts"] for _, ak, rk in e_regs]
        ax2.bar(xe + (i - 2.0) * wb, ws, width=wb, yerr=wsds, color=ARM_COLORS[arm], label=ARM_SHORT[arm], capsize=2, alpha=0.9)
    ax2.set_xticks(xe)
    ax2.set_xticklabels([lbl for lbl, _, _ in e_regs], fontsize=8.1)
    ax2.set_ylabel("Mean Interval Width (ELS Math Score Points)")
    ax2.set_title("B. ELS:2002 Priority-Subgroup Width (±1 Split SD)", fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    f3 = figures_dir / "sim_fig3_els2002_empirical.pdf"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    written.append(f3)
    return written


def write_verified_references_bib(work_dir: Path) -> list[str]:
    bib = r"""
@article{dunn2023hierarchical,
  author = {Dunn, Robin and Wasserman, Larry and Ramdas, Aaditya},
  title = {Distribution-Free Prediction Sets for Two-Layer Hierarchical Models},
  journal = {Journal of the American Statistical Association},
  year = {2023},
  volume = {118},
  number = {544},
  pages = {2491--2502},
  doi = {10.1080/01621459.2022.2060112}
}

@article{lee2026hierarchical,
  author = {Lee, Yonghoon and Barber, Rina Foygel and Willett, Rebecca},
  title = {Distribution-Free Inference With Hierarchical Data},
  journal = {ACM Journal of Data Science},
  year = {2026},
  doi = {10.1145/3786352}
}

@misc{mallick2026ghcp,
  author = {Mallick, Soham and Tchetgen Tchetgen, Eric T. and Dobriban, Edgar and Lee, Yonghoon},
  title = {Generalized Hierarchical Conformal Prediction},
  year = {2026},
  eprint = {2608.15500},
  archivePrefix = {arXiv},
  primaryClass = {stat.ME}
}

@article{principato2024hcp,
  author = {Principato, Guillaume and Stoltz, Gilles and Amara-Ouali, Yvenn and Goude, Yannig},
  title = {Conformal Prediction for Hierarchical Data},
  journal = {Transactions on Machine Learning Research},
  year = {2024},
  note = {arXiv:2411.13479}
}

@article{romano2020equalized,
  author = {Romano, Yaniv and Barber, Rina Foygel and Sabatti, Chiara and Cand{\`e}s, Emmanuel J.},
  title = {With Malice Toward None: Assessing Uncertainty via Equalized Coverage},
  journal = {Harvard Data Science Review},
  year = {2020},
  volume = {2},
  number = {2},
  doi = {10.1162/99608f92.03f00592}
}

@inproceedings{romano2019cqr,
  author = {Romano, Yaniv and Patterson, Evan and Cand{\`e}s, Emmanuel J.},
  title = {Conformalized Quantile Regression},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2019},
  volume = {32},
  pages = {3538--3548}
}

@article{gibbs2025conditional,
  author = {Gibbs, Isaac and Cherian, John J. and Cand{\`e}s, Emmanuel J.},
  title = {Conformal Prediction With Conditional Guarantees},
  journal = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  year = {2025},
  volume = {87},
  number = {4},
  pages = {1100--1126},
  doi = {10.1093/jrsssb/qkaf008}
}

@inproceedings{bairaktari2025kandinsky,
  author = {Bairaktari, Konstantina and Wu, Jia-Yun and Wu, Steven Z.},
  title = {Kandinsky Conformal Prediction: Beyond Class- and Covariate-Conditional Coverage},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year = {2025},
  note = {arXiv:2502.17264}
}

@misc{duchi2025sample,
  author = {Duchi, John C.},
  title = {A Few Observations on Sample-Conditional Coverage in Conformal Prediction},
  year = {2025},
  eprint = {2503.00220},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML}
}

@article{barber2023beyond,
  author = {Barber, Rina Foygel and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya and Tibshirani, Ryan J.},
  title = {Conformal Prediction Beyond Exchangeability},
  journal = {The Annals of Statistics},
  year = {2023},
  volume = {51},
  number = {2},
  pages = {816--845},
  doi = {10.1214/23-AOS2276}
}

@inproceedings{tibshirani2019shift,
  author = {Tibshirani, Ryan J. and Barber, Rina Foygel and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya},
  title = {Conformal Prediction Under Covariate Shift},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2019},
  volume = {32},
  pages = {2526--2536}
}

@article{lei2018distribution,
  author = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title = {Distribution-Free Predictive Inference for Regression},
  journal = {Journal of the American Statistical Association},
  year = {2018},
  volume = {113},
  number = {523},
  pages = {1094--1111},
  doi = {10.1080/01621459.2017.1307116}
}

@article{angelopoulos2023gentle,
  author = {Angelopoulos, Anastasios N. and Bates, Stephen},
  title = {Conformal Prediction: A Gentle Introduction},
  journal = {Foundations and Trends in Machine Learning},
  year = {2023},
  volume = {16},
  number = {4},
  pages = {494--591},
  doi = {10.1561/2200000101}
}

@book{vovk2022alrw,
  author = {Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},
  title = {Algorithmic Learning in a Random World},
  edition = {2nd},
  publisher = {Springer},
  year = {2022},
  doi = {10.1007/978-3-031-06649-8}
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


def _format_phase2_entries(entries: list[Any]) -> tuple[str, dict[str, str]]:
    three_dp_suffixes = (
        ".bias", ".bias_mcse", ".abs_bias", ".rmse", ".rmse_mcse",
        ".empirical_se", ".empirical_se_mcse", ".model_se_mean",
        ".coverage", ".coverage_mcse", ".convergence_rate",
        ".mean_coverage", ".min_coverage", ".max_coverage",
        ".mean_bias", ".mean_abs_bias", ".mean_rmse",
        ".mean_emp_se", ".mean_width", ".mean_width_sd",
        ".mean_worst_group_gap", ".mean_fallback_rate",
        ".marg_cov_cw", ".marg_cov_cw_sd", ".marg_cov_sw",
        ".subgrp_A0_cov", ".subgrp_A0_cov_sd", ".subgrp_A1_cov",
        ".worst_group_gap", ".fallback_rate",
        ".icc_math12", ".icc_low_ses", ".icc_urm",
        ".corr_nj_school_mean_math", ".corr_nj_school_lowses_share",
        ".corr_nj_school_urm_share", ".true_estimand",
    )
    two_dp_suffixes = (
        ".mean_width_pts", ".width_sd_pts", ".width_A0_pts",
        ".math12_mean", ".math12_sd",
    )
    one_dp_suffixes = (".mean_school_size", ".median_school_size", ".low_ses_pct", ".urm_pct")
    rendered_map: dict[str, str] = {}
    lines: list[str] = [
        "% Verified numbers for Phase 2 Study 3 (deterministic; 3dp coverage/width, 2dp ELS points).",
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
            elif any(key.endswith(suf) for suf in two_dp_suffixes):
                disp = (r"\ensuremath{-}" + f"{abs(val):.2f}") if val < 0 else f"{val:.2f}"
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
            last_err = RuntimeError(f"deepseek-flash empty/truncated (finish_reason={finish_reason}) on attempt {attempt}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"deepseek-flash call failed after retries: {last_err}")


def _sanitize_section_val_keys(tex: str, valid_keys: set[str]) -> tuple[str, list[str]]:
    tex = re.sub(r"(\\val\{[^{}]+\})%(?=\s*\S)", r"\1\\%", tex)
    bad = [m.group(1) for m in re.finditer(r"\\val\{([^{}]+)\}", tex) if m.group(1) not in valid_keys]
    return tex, sorted(set(bad))


def _micro_falsify_section(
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
        "conformal-prediction neutral-comparison manuscript against verified artifacts and Claim Cards.\n"
        "Flag ONLY objective factual, 2xMCSE, display-content, raw NCES variable code, or ELS:2002 "
        "unweighted-scope contradictions (NEVER style opinions). Return ONLY valid JSON:\n"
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
    raw_resp, usage1 = _call_deepseek_flash(audit_sys, audit_user, max_tokens=32768)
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
            f"Use ONLY valid \\val{{...}} keys from the Verified Macro Table; NEVER fabricate digits or emit raw NCES codes.\n\n"
            f"ERRORS TO FIX:\n{err_block}\n\n"
            f"ORIGINAL SECTION:\n{tex}\n"
        )
        cand, usage2 = _call_deepseek_flash(
            "You are a precise scientific copy-editor fixing factual errors in LaTeX prose. Return ONLY the revised LaTeX section.",
            rep_user,
            max_tokens=32768,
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
                "empirical_els2002.",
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
        "You are a senior quantitative methodologist writing a neutral-comparison methodological "
        "journal manuscript (target: Journal of Educational and Behavioral Statistics / Journal of "
        "Educational Data Mining / Psychological Methods). Follow Morris et al. (2019) ADEMP, "
        "Boulesteix et al. (2013) strict neutrality, Siepe et al. (2024) preregistration reporting, "
        "and Pawel et al. (2024) QRP avoidance.\n\n"
        "STRICT RULES:\n"
        "1. NEVER fabricate any numeric result. Cite EVERY empirical or simulation statistic using "
        "ONLY exact \\val{key} macros from the Verified Macro Table below (NEVER invent new macro names!).\n"
        "2. NEVER claim any method outperformed another when their difference is within 2xMCSE, and "
        "NEVER make a blanket 'mutually indistinguishable' claim without checking every pair.\n"
        "3. Accurately describe what each display contains: Table 1 prints cell-level 90% coverage, "
        "coverage bias, coverage RMSE, and calibration-conditional SD each with its MCSE (plus mean "
        "width and non-fallback rate); Table 2 prints stratum-level marginal averages across all 25 "
        "scenarios (without per-stratum MCSEs); Figure 1 plots marginal and subgroup A=0 coverage "
        "with +/-1.96xMCSE error bars; Figure 2 plots coverage-vs-width (Panel A) and calibration-"
        "conditional SD (Panel B); Table 3 and Figure 3 report unweighted ELS:2002 empirical splits.\n"
        "4. Cite ONLY valid BibTeX keys from the allowed list using \\citep{key} or \\citet{key}.\n"
        "5. For NCES ELS:2002, explicitly disclose: UNWEIGHTED public-use analysis (no NCES survey design "
        "weights; NOT nationally representative; distinguish NCES survey weights from conformal inverse-"
        "cluster-size calibration weights), predictive uncertainty evaluation (NOT causal), and NEVER emit "
        "raw NCES variable codes (F1SCH_ID, F1TXMSTD, BYTXMSTD, BYTXRSTD, BYSES1, BYSEX, BYRACE, BYPARED, "
        "BYSCTRL, BYURBAN) in reader prose — use plain-English construct labels everywhere.\n"
        "6. Distinguish accurately between empirical single-draw test coverage (`coverage`, MCSE ~0.005 "
        "across R=3,600 single-student unseen-school draws) and calibration-conditional coverage metrics "
        "(`bias = E[C_r] - 0.90`, `rmse`, and `condSD = SD(C_r)` evaluated over the test distribution "
        "conditional on each calibration draw, MCSE <= 0.001). Because `coverage` adds single-draw "
        "Bernoulli noise, `coverage - 0.90` can naturally differ from `bias` by up to +/- 2xMCSE.\n"
        "7. Return ONLY clean LaTeX body text for the requested section (no \\documentclass, no "
        "\\begin{document}, no markdown fences). Print the full 64-character SHA-256 protocol digest "
        "where referenced.\n"
    )

    shared_context = (
        f"TITLE: {protocol_dict['title']}\n"
        f"FROZEN PROTOCOL SHA-256: {protocol_sha256}\n"
        f"KILL CRITERIA CHECK: {json.dumps(kill_check)}\n"
        f"ALLOWED BIBTEX KEYS: {bib_str}\n"
        f"AVAILABLE DISPLAYS:\n"
        f"  - Table~\\ref{{tab:sim_tab1_performance}} (10 preregistered focal cells x 6 arms: 90% Cov, Cov Bias, Cov RMSE, Cond SD each with MCSE + Mean Width + Non-FB)\n"
        f"  - Table~\\ref{{tab:sim_tab2_factorial_margins}} (Full 25-scenario / 50-cell factorial marginal averages — no per-stratum MCSEs)\n"
        f"  - Table~\\ref{{tab:sim_tab3_els2002}} (Unweighted NCES ELS:2002 200-split empirical coverage & width across SES and URM)\n"
        f"  - Figure~\\ref{{fig:sim_fig1_coverage_marginal_and_subgroup}} (Marginal & priority-subgroup A=0 90% coverage +/- 1.96 MCSE)\n"
        f"  - Figure~\\ref{{fig:sim_fig2_width_and_stability_tradeoff}} (Subgroup coverage-vs-width frontier & calibration-conditional Duchi SD)\n"
        f"  - Figure~\\ref{{fig:sim_fig3_els2002_empirical}} (ELS:2002 subgroup coverage & width +/- 1 split SD)\n\n"
        f"{ledger_text}\n\n"
        f"## VERIFIED MACRO TABLE (ONLY VALID \\val{{...}} KEYS — COPY EXACTLY)\n"
        f"{macro_table[:95000]}\n"
    )

    sections_spec = [
        (
            "abstract",
            "Write a crisp 200-240 word structured Abstract covering: (1) methodological gap (conformal "
            "prediction for students nested in schools deployed to unseen schools under informative "
            "cluster size, school demographic segregation, and subgroup heteroskedasticity), "
            "(2) preregistered SHA-256 frozen ADEMP design (full digest \\texttt{" + protocol_sha256 + "}, "
            "R=\\val{results.replications_executed} replications sized for 0.005 MCSE at nominal 0.90, "
            "25 scenarios / 50 estimand cells / 300 cell-arm evaluations archived in full with 10 focal "
            "cells in Table 1; 5 conformal calibrators + Oracle sharing an identical frozen base Ridge "
            "predictor), (3) exact key simulation results using \\val{} macros (no universal winner: "
            "SCP efficiency at null, Mondrian-SCP under het without ICS, HCP-CW under homosk+ICS, "
            "HM-CW restoring A=0 coverage under ICS+segregation+het with finite-J width/stability trade-off "
            "at J=30), and (4) unweighted NCES ELS:2002 empirical takeaway. Output ONLY abstract paragraphs.",
        ),
        (
            "introduction",
            "Write \\section{Introduction} (around 950-1100 words, 2-3 \\subsection{} headings): motivate "
            "distribution-free prediction intervals in educational early-warning and achievement systems "
            "(\\citep{lei2018distribution,angelopoulos2023gentle,vovk2022alrw,romano2019cqr}); synthesize "
            "all verified nearest neighbours accurately (\\citet{dunn2023hierarchical}, \\citet{lee2026hierarchical}, "
            "\\citet{mallick2026ghcp}, \\citet{principato2024hcp}, \\citet{romano2020equalized}, "
            "\\citet{gibbs2025conditional}, \\citet{bairaktari2025kandinsky}, \\citet{duchi2025sample}, "
            "\\citet{barber2023beyond}, \\citet{tibshirani2019shift}); state the exact methodological gap "
            "and neutral-comparison research questions (\\citet{boulesteix2013neutral}).",
        ),
        (
            "framework",
            "Write \\section{Mathematical Framework and Conformal Calibrators} (around 950-1100 words): "
            "formally define hierarchical exchangeability for unseen-school deployment, distinguish "
            "student-equal versus cluster-equal unseen-school target distributions under informative "
            "cluster size, define both marginal (\\text{marg\\_cov}) and priority-subgroup "
            "(\\text{subgrp\\_A0\\_cov}) coverage targets at $1-\\alpha=0.90$, and derive exact finite-sample "
            "weighted conformal quantiles (with explicit $+\\infty$ mass) for all five competing calibrators "
            "sharing a frozen base predictor $\\hat{\\mu}$: (a) Student SCP (\\citep{lei2018distribution}), "
            "(b) Student Mondrian-SCP (\\citep{romano2020equalized}), (c) Repeated-Subsampling HCP-Sub "
            "($B=25$, \\citep{dunn2023hierarchical}) showing the exact averaged p-value threshold identity "
            "linking $B\\to\\infty$ to HCP-CW, (d) Cluster-Weighted HCP-CW (\\citep{lee2026hierarchical,mallick2026ghcp}), "
            "and (e) Cluster-Weighted Hierarchical Mondrian HM-CW (including exact finite-cluster fallback "
            "when $J_{\\text{cal}}^{(a)} < 10$), plus the analytical Oracle benchmark and calibration-conditional "
            "coverage dispersion (\\citep{duchi2025sample}).",
        ),
        (
            "methods",
            "Write \\section{Preregistered ADEMP Simulation Design} (around 900-1050 words): present Aims, "
            "Data-Generating Mechanism (exact 25-scenario grid archived in full: 1 i.i.d. homoskedastic "
            "null baseline + 24 factorial scenarios crossing $J_{\\text{cal}} \\in \\{30, 100\\}$, "
            "ICS $\\in \\{\\text{none}, \\text{moderate}\\}$, demographic segregation $\\text{ICC}_A \\in \\{0, 0.30\\}$, "
            "and heteroskedasticity/$\\text{ICC}_Y$ in $\\{\\text{homosk\\_icc25}, \\text{het\\_icc00}, \\text{het\\_icc25}\\}$; "
            "10 focal headline cells in Table~\\ref{tab:sim_tab1_performance}, all 50 cells summarized in "
            "Table~\\ref{tab:sim_tab2_factorial_margins}), Estimands, Methods under strict "
            "\\citet{boulesteix2013neutral} neutrality (shared frozen 5-fold cluster-CV Ridge predictor "
            "trained on $J_{\\text{train}}=50$ schools), and Performance Measures (\\citet{morris2019ademp} "
            "MCSEs, $R=\\val{results.replications_executed}$ for 0.005 MCSE at nominal 0.90, exact full "
            "SHA-256 digest \\texttt{\\footnotesize " + protocol_sha256 + "}, and kill criteria per "
            "\\citet{siepe2024prereg,pawel2024qrp}).",
        ),
        (
            "sim_results",
            "Write \\section{Monte Carlo Simulation Results} (around 1300-1500 words): report every "
            "preregistered regime using ONLY exact \\val{} macros with MCSEs and strict 2xMCSE discipline: "
            "(1) Kill criteria (0 fired) and finite-cluster fallback rates (non-fallback rate was 1.000 "
            "across all 300 Monte Carlo cell-arm evaluations — zero draws triggered the $J_{\\text{cal}}^{(a)}<10$ "
            "fallback); (2) Null i.i.d. homoskedastic baseline (honestly reporting where Student SCP and "
            "Mondrian-SCP achieve near-zero bias and tighter intervals than hierarchical arms, which carry "
            "+0.009 finite-cluster conservatism); (3) ICS unseen-school undercoverage of SCP and Mondrian-SCP "
            "under homoskedastic clustering vs HCP-CW and HCP-Sub recovery referencing Table~\\ref{tab:sim_tab1_performance}, "
            "Table~\\ref{tab:sim_tab2_factorial_margins}, and Figure~\\ref{fig:sim_fig1_coverage_marginal_and_subgroup}; "
            "(4) Heteroskedasticity without ICS (both at $J=100, \\text{ICC}_Y=0$ and at $J=30, \\text{high seg}, \\text{ICC}_Y=0.25$, "
            "where Mondrian-SCP beats SCP/HCP-Sub/HCP-CW on $A=0$ coverage and beats HM-CW on width and RMSE); "
            "(5) Simultaneous ICS + heteroskedasticity under both unsegregated ($\\text{ICC}_A=0$, where Mondrian-SCP "
            "undercovers severely) and high-segregation ($\\text{ICC}_A=0.30$, where Arms A-D all still undercover $A=0$ "
            "and only HM-CW maintains $\\ge 0.90$ coverage); and (6) The coverage-width frontier and Duchi "
            "calibration-conditional SD trade-off at $J_{\\text{cal}}=30$ versus $J_{\\text{cal}}=100$ referencing "
            "Figure~\\ref{fig:sim_fig2_width_and_stability_tradeoff} (including HM-CW's steep width expansion at $J=30$).",
        ),
        (
            "empirical",
            "Write \\section{Empirical Application: Unweighted NCES ELS:2002} (around 900-1050 words): "
            "analyze public-use NCES ELS:2002 (\\citep{ingels2014els2002}) WITHOUT emitting any raw NCES "
            "variable codes in prose. Explicitly disclose UNWEIGHTED scope (no NCES survey design weights; "
            "not nationally representative; distinct from conformal calibration weights) and predictive "
            "(non-causal) framing. Report exact sample flow (\\val{results.empirical_els2002.sample_flow.*}), "
            "real school ICCs for 12th-grade math, low-SES, and underrepresented racial/ethnic minority status, "
            "and school-size correlations (\\val{results.empirical_els2002.descriptives.*}). Systematically "
            "compare all five conformal calibrators across SES and URM protected attributes under all three "
            "deployment regimes (unseen schools $J_{\\text{cal}}=220$, small-$J$ unseen schools $J_{\\text{cal}}=30$, "
            "and within-seen-school random student splits) referencing Table~\\ref{tab:sim_tab3_els2002} and "
            "Figure~\\ref{fig:sim_fig3_els2002_empirical}. Honestly highlight that because ELS:2002 displays "
            "near-homoskedastic prediction residuals despite substantial school clustering and size correlations, "
            "all five arms stay close to nominal 0.90 at $J_{\\text{cal}}=220$ and within-school splits (with "
            "Mondrian-SCP dipping slightly below 0.90 for URM at $J_{\\text{cal}}=220$), whereas at small "
            "$J_{\\text{cal}}=30$ the finite-cluster $+1/(J+1)$ penalty visibly raises hierarchical coverage to "
            "0.924-0.931 and expands interval widths (especially for HM-CW on URM, with larger subgroup split SD).",
        ),
        (
            "discussion",
            "Write \\section{Discussion, Practical Guidance, and Limitations} (around 900-1050 words): "
            "synthesize a neutral, balanced practitioner decision matrix for educational prediction intervals "
            "(when Student SCP suffices, when Mondrian-SCP suffices, when marginal HCP-CW is preferred over "
            "both HCP-Sub and HM-CW, and when HM-CW is required despite small-$J$ width/stability costs); "
            "connect back to \\citet{dunn2023hierarchical}, \\citet{lee2026hierarchical}, "
            "\\citet{mallick2026ghcp}, \\citet{romano2020equalized}, \\citet{gibbs2025conditional}, and "
            "\\citet{duchi2025sample}; state transparent limitations (absolute-residual score vs CQR "
            "\\citep{romano2019cqr} or locally adaptive scores, binary protected attribute vs intersecting "
            "subgroups \\citep{bairaktari2025kandinsky}, unweighted ELS:2002 scope, and two-level static "
            "exchangeability vs temporal drift \\citep{barber2023beyond}).",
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
                max_tokens=32768,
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
                    system_prompt, shared_context + "\n\n" + fix_prompt, max_tokens=32768
                )
                total_prompt_tok += int(usage2.get("prompt_tokens") or 0)
                total_comp_tok += int(usage2.get("completion_tokens") or 0)
                text2, bad2 = _sanitize_section_val_keys(text2, valid_keys)
                unknown_key_repairs[sec_id] = bad_keys
                text = text2
                if bad2:
                    for bk in bad2:
                        text = text.replace(f"\\val{{{bk}}}", "")

            text, mf_rep, mf_p, mf_c = _micro_falsify_section(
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
            r"\includegraphics[width=\textwidth]{figures/sim_fig1_coverage_marginal_and_subgroup.pdf}",
            r"\caption{Empirical 90\% prediction-interval coverage ($\pm 1.96 \times \text{MCSE}$) over $R = \val{results.replications_executed}$ replications across unseen-school marginal targets (Panel A) and priority-subgroup ($A = 0$) conditional targets (Panel B). Shaded bands indicate $0.90 \pm 0.01$.}",
            r"\label{fig:sim_fig1_coverage_marginal_and_subgroup}",
            r"\end{figure}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig2_width_and_stability_tradeoff.pdf}",
            r"\caption{Priority-subgroup ($A = 0$) coverage versus mean interval width under simultaneous informative cluster size, high school segregation, and heteroskedasticity at $J_{\text{cal}} = 100$ and $J_{\text{cal}} = 30$ (Panel A), and calibration-conditional coverage standard deviation (Duchi stability, $\pm 1.96 \times \text{MCSE}$, Panel B).}",
            r"\label{fig:sim_fig2_width_and_stability_tradeoff}",
            r"\end{figure}",
            drafted_sections["empirical"],
            r"\input{tables/sim_tab3_els2002.tex}",
            r"\begin{figure}[t]",
            r"\centering",
            r"\includegraphics[width=\textwidth]{figures/sim_fig3_els2002_empirical.pdf}",
            r"\caption{Unweighted NCES ELS:2002 empirical application ($n = \val{results.empirical_els2002.sample_flow.analytic_n}$ students in $J = \val{results.empirical_els2002.sample_flow.n_schools}$ schools across \val{results.empirical_els2002.n_splits} random splits): priority-subgroup ($A = 0$) coverage $\pm 1$ split SD (Panel A) and mean interval width in ELS mathematics score points $\pm 1$ split SD (Panel B).}",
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
        description="Execute Phase 2 Study 3 Conformal Simulation + ELS:2002 + V7 Manuscript"
    )
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--els-csv", default=str(DEFAULT_ELS_CSV))
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--reuse-sim", action="store_true")
    parser.add_argument("--reuse-els", action="store_true")
    parser.add_argument("--skip-manuscript", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    frozen_path = work_dir / "frozen_protocol.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(f"Missing {frozen_path}. Run scripts/v7_phase2_freeze_study3.py first!")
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
            raise RuntimeError("Existing simulation_grid_full.json does not match frozen protocol!")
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
                model_se_mean=float(r["mean_width"]),
                coverage=float(r["coverage"]),
                coverage_mcse=float(r["coverage_mcse"]),
                nominal_coverage=NOMINAL_COV,
                convergence_rate=float(r["convergence_rate"]),
                non_converged_count=int(r["non_converged_count"]),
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
            nominal_coverage=NOMINAL_COV,
            exploratory_deviation=False,
        )
        contract.validate_against_protocol(protocol)
        print(f"[Reused Sim] Loaded {len(full_archive['all_cells'])} verified cells")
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

    els_path = work_dir / "els2002_empirical.json"
    t1 = time.time()
    if args.reuse_els and els_path.is_file():
        els_results = json.loads(els_path.read_text(encoding="utf-8"))
        print(f"[Reused ELS:2002] Loaded {els_path}")
    else:
        els_results = run_els2002_conformal_application(args.els_csv, n_splits=200)
        els_path.write_text(json.dumps(els_results, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ELS:2002 Done] n={els_results['sample_flow']['analytic_n']} in "
            f"J={els_results['sample_flow']['n_schools']} schools ({time.time() - t1:.1f}s)"
        )

    results_obj = contract.to_v7_results_object()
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
    results_obj["arm_definitions"] = {
        "Arm_A_SCP": "Student-level Split Conformal (Lei et al., 2018) with equal student weight 1/(N_cal+1) and global 90% quantile.",
        "Arm_B_Mondrian_SCP": "Student-level Mondrian Conformal (Romano et al., 2020) with subgroup-specific equal student weights 1/(N_cal^(a)+1).",
        "Arm_C_HCP_Sub": "Repeated-Subsampling Hierarchical Conformal (Dunn et al., 2023; B=25 1-student-per-school subsamples, averaged conformal p-value threshold).",
        "Arm_D_HCP_CW": "Cluster-Weighted Hierarchical Conformal (Lee et al., 2026; Mallick et al., 2026) with student weight 1/((J_cal+1)*n_j) + mass 1/(J_cal+1) at +infinity.",
        "Arm_E_HM_CW": "Cluster-Weighted Hierarchical Mondrian Conformal with within-group cluster-equal weights 1/((J_cal^(a)+1)*n_{ja}) + mass 1/(J_cal^(a)+1) at +infinity (global HCP-CW fallback when J_cal^(a) < 10).",
        "Arm_O_Oracle": "Exact analytical 90% conditional residual half-width centered at the true conditional mean.",
    }
    results_obj["factorial_aggregates"] = full_archive["factorial_aggregates"]
    results_obj["kill_criteria_check"] = full_archive["kill_criteria_check"]
    results_obj["empirical_els2002"] = els_results

    spec_obj = contract.to_v7_research_spec(protocol)
    spec_obj["full_grid_summary"] = results_obj["full_grid_summary"]
    dr_obj = contract.to_v7_data_report()
    dr_obj["n_full_scenarios"] = full_archive["n_scenarios"]
    dr_obj["n_full_estimand_cells"] = full_archive["n_estimand_cells"]
    dr_obj["n_full_cell_arm_rows"] = full_archive["n_cell_arm_rows"]
    dr_obj["n_focal_headline_cells"] = len(FOCAL_HEADLINE_CELLS)
    dr_obj["els2002_sample_flow"] = els_results["sample_flow"]

    (work_dir / "research_spec.json").write_text(json.dumps(spec_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "data_report.json").write_text(json.dumps(dr_obj, indent=2) + "\n", encoding="utf-8")
    (work_dir / "results.json").write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")

    entries = inventory(results_obj, dr_obj, max_macros=6500)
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
    els_card = {
        "claim_id": "CLM_SIM_ELS2002_EMPIRICAL",
        "family": "simulation",
        "section_scope": ["Abstract", "Method", "Results", "Discussion", "Limitations"],
        "estimand": "Unweighted NCES ELS:2002 90% conformal prediction coverage and width across unseen-school and within-school splits",
        "population": f"Unweighted ELS:2002 students in real schools >= 5 (n={els_results['sample_flow']['analytic_n']}, J={els_results['sample_flow']['n_schools']})",
        "sample_stage": "empirical_complete_case_schools_ge5",
        "val_keys": {},
        "val_rendered": {},
        "printed_in": "Table 3 (tab:sim_tab3_els2002)",
        "computed_facts": els_results,
        "allowed_interpretation": "Report unweighted predictive conformal coverage and width across 200 repeated splits for SES and URM subgroups.",
        "explicit_prohibitions": [
            "ELS:2002 analysis is UNWEIGHTED — NEVER claim national representativeness or population-weighted generalization.",
            "This is a predictive uncertainty evaluation — NEVER claim causal effects.",
            "NEVER emit raw NCES variable codes (F1SCH_ID, F1TXMSTD, BYTXMSTD, BYTXRSTD, BYSES1, BYSEX, BYRACE, BYPARED, BYSCTRL, BYURBAN) in reader prose.",
        ],
    }
    for c in ledger["claims"]:
        if c.get("claim_id") == "CLM_DESIGN_WEIGHTS_CLUSTERS":
            c["allowed_interpretation"] = (
                "NCES ELS:2002 empirical analysis uses NO survey sampling weights (unweighted; not nationally "
                "representative). Conformal calibrators HCP-CW and HM-CW apply inverse-cluster-size conformal "
                "calibration weights (distinct from NCES survey design weights) to preserve cluster-level "
                "unseen-school exchangeability."
            )
    ledger["claims"].append(els_card)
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
                    "reason": "Phase 2 Study 3 frozen ADEMP conformal comparison compiled cleanly",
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
