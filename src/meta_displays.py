"""QMARS Version 12 (`v12.0.0`) Milestone M3: Publication-Grade Synthesis Table &
Vector Graphics Grammar (`src/meta_displays.py`).

Generates:
  1. Four deterministic 100% `\\val{}`-locked `booktabs` LaTeX tables (`tables/meta_tab1..4.tex`)
     across all three synthesis engines (`pairwise_che`, `masem`, `nma`).
  2. Four deterministic vector PDF figures (`figures/meta_fig1..4.pdf`, plus paginated
     appendix forest continuations `figures/meta_fig_a1_forest_p*.pdf` whenever `M > 40`)
     engineered to pass `audit_pdf_visual_geometry` with `0` bounding-box overlaps,
     `0` page-edge clips, and `0` raw `snake_case` identifier leaks.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HUMAN_LABEL_MAP: dict[str, str] = {
    "no_contact": "No Contact",
    "self_help": "Self-Help",
    "ind_counseling": "Individual Counseling",
    "grp_counseling": "Group Counseling",
    "acog": "Cognitive Anxiety",
    "asom": "Somatic Anxiety",
    "conf": "Self-Confidence",
    "perf": "Athletic Performance",
    "deltype": "Delinquency Subtype",
    "pubstatus": "Publication Status",
    "ablat": "Absolute Latitude",
    "alloc": "Allocation Method",
    "year": "Publication Year",
    "meta": "Metacognitive Prompts",
    "grade": "Grade Level",
    "length": "Duration (Weeks)",
    "feedback": "Teacher Feedback",
    "general": "General Delinquency",
    "overt": "Overt Delinquency",
    "covert": "Covert Delinquency",
    "ind_acog": "Indirect (Cog. Anxiety -> Conf. -> Perf.)",
    "ind_asom": "Indirect (Som. Anxiety -> Conf. -> Perf.)",
    "meta_assink2016": "Assink & Wibbelink (2016)",
    "meta_konstantopoulos2011": "Konstantopoulos (2011)",
    "meta_bangertdrowns2004": "Bangert-Drowns et al. (2004)",
    "meta_bcg_clinical": "Colditz et al. (1994) BCG",
    "meta_craft2003_masem": "Craft et al. (2003)",
    "meta_becker2007_masem": "Becker (2007)",
    "meta_hasselblad1998_nma": "Hasselblad (1998)",
}


def humanize_meta_token(raw: Any, *, context_mod: str = "") -> str:
    s = str(raw or "").strip()
    if not s:
        return "Unspecified"
    cmod = context_mod.strip().lower()
    if cmod == "pubstatus":
        if s in {"0", "0.0", "unpublished", "no"}:
            return "Unpublished"
        if s in {"1", "1.0", "published", "yes"}:
            return "Published"
    low = s.lower()
    if low.startswith("within_"):
        rest = s[len("within_") :]
        return f"Within-Study Centered ({humanize_meta_token(rest, context_mod=context_mod)})"
    if low.startswith("between_"):
        rest = s[len("between_") :]
        return f"Between-Study Cluster Mean ({humanize_meta_token(rest, context_mod=context_mod)})"
    if low in {"pubstatus0", "pubstatus_0"}:
        return "Publication Status: Unpublished"
    if low in {"pubstatus1", "pubstatus_1"}:
        return "Publication Status: Published"
    if low in _HUMAN_LABEL_MAP:
        return _HUMAN_LABEL_MAP[low]
    if low.startswith("meta_"):
        return humanize_meta_token(s[len("meta_") :])
    if low in {"intrcpt", "intercept", "(intercept)"}:
        return "Intercept"
    for k, v in _HUMAN_LABEL_MAP.items():
        if low.startswith(k) and len(s) > len(k):
            rest = s[len(k) :].strip("._: ")
            return f"{v}: {humanize_meta_token(rest, context_mod=k)}" if rest else v
    cleaned = re.sub(r"[_]+", " ", s).strip()
    if cleaned.isdigit():
        return f"Study {cleaned}"
    return cleaned.title() if cleaned.islower() else cleaned


def _tex_escape(text: Any) -> str:
    s = str(text or "")
    for ch, rep in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        s = s.replace(ch, rep)
    return s


def _fmt_p_cell(raw_val: Any, macro_key: str) -> str:
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and float(raw_val) < 0.0005:
        return "$< .001$"
    return f"\\val{{{macro_key}}}"


# ---------------------------------------------------------------------------
# 1. Deterministic `\val{}`-Locked `booktabs` Tables (`tables/meta_tab1..4.tex`)
# ---------------------------------------------------------------------------
def _build_tables_pairwise_che(results: Mapping[str, Any], tables_dir: Path) -> list[dict[str, Any]]:
    subgroups = results.get("subgroups") if isinstance(results.get("subgroups"), Mapping) else {}
    moderators = results.get("moderators") if isinstance(results.get("moderators"), Mapping) else {}
    rho_sweep = results.get("rho_sensitivity") if isinstance(results.get("rho_sensitivity"), Sequence) else []
    glmm = results.get("glmm_binomial_sensitivity") if isinstance(results.get("glmm_binomial_sensitivity"), Mapping) else None
    mv = ((results.get("publication_bias") or {}).get("mathur_vanderweele") or {})

    # Table 1: PRISMA 2020 / Corpus Accounting & Subgroup Characteristics
    is_curated = str(results.get("input_regime") or "") == "curated_table"
    sg_rows_tex: list[str] = []
    for mod_key, lv_map in subgroups.items():
        if not isinstance(lv_map, Mapping):
            continue
        m_lbl = _tex_escape(humanize_meta_token(mod_key))
        for lv_key, lv_obj in lv_map.items():
            if not isinstance(lv_obj, Mapping):
                continue
            p_base = f"results.subgroups.{mod_key}.{lv_key}"
            lv_lbl = _tex_escape(humanize_meta_token(lv_key, context_mod=str(mod_key)))
            if lv_obj.get("single_study_cluster") or int(lv_obj.get("k_studies_count") or 0) < 2:
                rng_txt = (
                    f" (range [$\\val{{{p_base}.min_yi}}, \\val{{{p_base}.max_yi}}$]; $K = 1$ descriptive)"
                    if lv_obj.get("min_yi") is not None
                    else " ($K = 1$ descriptive; CR2 inference omitted)"
                )
                sg_rows_tex.append(
                    f"{m_lbl}: {lv_lbl} & \\val{{{p_base}.k_studies_count}} & \\val{{{p_base}.m_effects_count}} & "
                    f"\\val{{{p_base}.estimate}}{rng_txt} \\\\"
                )
                continue
            df_v = lv_obj.get("df_satt")
            low_df_dag = "$^\\dagger$" if (df_v is not None and float(df_v) < 4.0) else ""
            df_macro = f" ($df_{{\\mathrm{{Satt}}}} = \\val{{{p_base}.df_satt}}${low_df_dag})" if df_v is not None else ""
            sg_rows_tex.append(
                f"{m_lbl}: {lv_lbl} & \\val{{{p_base}.k_studies_count}} & \\val{{{p_base}.m_effects_count}} & "
                f"\\val{{{p_base}.estimate}} [$\\val{{{p_base}.ci_lower}}, \\val{{{p_base}.ci_upper}}$]{df_macro} \\\\"
            )

    sg_panel = ""
    if sg_rows_tex:
        sg_panel = (
            "\\midrule\n"
            "\\multicolumn{4}{l}{\\textit{Panel B: Primary Subgroup Breakdown}} \\\\\n"
            + "\n".join(sg_rows_tex)
            + "\n"
        )

    if is_curated:
        panel_a_hdr = "\\multicolumn{4}{l}{\\textit{Panel A: Curated Synthesis Corpus Provenance}} \\\\\n"
        intake_rows = (
            "Curated Source Studies Verified & \\val{results.prisma_summary.identified_records_count} & "
            "\\val{results.corpus_summary.m_effects_count} & Complete precomputed $g$ \\& $v_g$ rows \\\\\n"
        )
    else:
        panel_a_hdr = "\\multicolumn{4}{l}{\\textit{Panel A: PRISMA 2020 Identification to Inclusion Flow}} \\\\\n"
        intake_rows = (
            "Records Identified & \\val{results.prisma_summary.identified_records_count} & --- & Bibliographic search records \\\\\n"
            "Records Screened & \\val{results.prisma_summary.records_screened_count} & --- & Post-deduplication screening \\\\\n"
            "Full-Text Reports Assessed & \\val{results.prisma_summary.full_text_assessed_count} & --- & Full-text eligibility \\& quote audit \\\\\n"
        )

    tab1 = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Synthesis Corpus Accounting and Primary Subgroup Summary}\n"
        "\\label{tab:meta_tab1}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lrrr}\n"
        "\\toprule\n"
        "Synthesis Stage / Stratum & Studies ($K$) & Effects ($M$) & Summary / Pooled Estimate [95\\% CI] \\\\\n"
        "\\midrule\n"
        f"{panel_a_hdr}"
        f"{intake_rows}"
        "Included Synthesis Corpus & \\val{results.corpus_summary.k_studies_count} & \\val{results.corpus_summary.m_effects_count} & "
        "\\val{results.primary_pooled.estimate} [$\\val{results.primary_pooled.ci_lower}, \\val{results.primary_pooled.ci_upper}$] \\\\\n"
        "Polarity-Inverted Rows & --- & \\val{data_report.n_polarity_flipped_count} & Sign-aligned to target construct \\\\\n"
        f"{sg_panel}"
        "\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\begin{flushleft}\\footnotesize \\textit{Note.} Subgroup intervals use small-sample CR2 Satterthwaite degrees of freedom; "
        "$^\\dagger$indicates $df_{\\mathrm{Satt}} < 4.0$, where small-sample inference is treated as descriptive rather than confirmatory.\\end{flushleft}\n"
        "\\end{table}\n"
    )
    (tables_dir / "meta_tab1_characteristics.tex").write_text(tab1, encoding="utf-8")

    # Table 2: Primary Pooled Effects, Standard 3-Level REML Benchmark, Variance Components, and 95% PI
    est_title = _tex_escape((results.get("primary_pooled") or {}).get("estimator") or "Random-Effects REML Synthesis")
    base_3l = results.get("baseline_3level_reml") if isinstance(results.get("baseline_3level_reml"), Mapping) else None
    base_3l_row = ""
    if base_3l and base_3l.get("estimate") is not None:
        b3_p = _fmt_p_cell(base_3l.get("p_value"), "results.baseline_3level_reml.p_value")
        base_3l_row = (
            "Standard 3-Level REML Benchmark ($\\rho = 0$, Model $t$) & "
            "\\val{results.baseline_3level_reml.estimate} & \\val{results.baseline_3level_reml.se_model} & "
            "[$\\val{results.baseline_3level_reml.ci_lower}, \\val{results.baseline_3level_reml.ci_upper}$] & "
            f"\\val{{results.baseline_3level_reml.df_model}} & {b3_p} \\\\\n"
        )
    glmm_row = ""
    if glmm and glmm.get("estimate_log_or") is not None:
        glmm_row = (
            "Binomial-Normal Exact GLMM ($\\ln\\mathrm{OR}$) & "
            "\\val{results.glmm_binomial_sensitivity.estimate_log_or} & "
            "\\val{results.glmm_binomial_sensitivity.se} & "
            "[$\\val{results.glmm_binomial_sensitivity.ci_lower}, \\val{results.glmm_binomial_sensitivity.ci_upper}$] & "
            "--- & \\val{results.glmm_binomial_sensitivity.p_value} \\\\\n"
        )

    het = results.get("heterogeneity") or {}
    tau_ci_str = (
        "[$\\val{results.heterogeneity.tau_ci_lower}, \\val{results.heterogeneity.tau_ci_upper}$]"
        if het.get("tau_ci_lower") is not None and het.get("tau_ci_upper") is not None
        else "---"
    )
    omega_ci_str = (
        "[$\\val{results.heterogeneity.omega_ci_lower}, \\val{results.heterogeneity.omega_ci_upper}$]"
        if het.get("omega_ci_lower") is not None and het.get("omega_ci_upper") is not None
        else "---"
    )
    q_p_raw = het.get("q_pvalue")
    q_p_str = "$< .0001$" if (isinstance(q_p_raw, (int, float)) and float(q_p_raw) < 1e-4) else "\\val{results.heterogeneity.q_pvalue}"

    tab2 = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Primary Pooled Effect Estimate, Standard 3-Level Benchmark, Multilevel Variance Components, and 95\\% Prediction Interval}\n"
        "\\label{tab:meta_tab2}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lrrrrr}\n"
        "\\toprule\n"
        "Parameter / Heterogeneity Component & Estimate & $SE$ & 95\\% Interval & $df$ / $df_{\\mathrm{Satt}}$ & $p$ \\\\\n"
        "\\midrule\n"
        f"{est_title} ($\\hat{{\\mu}}$) & \\val{{results.primary_pooled.estimate}} & \\val{{results.primary_pooled.se}} & "
        "[$\\val{results.primary_pooled.ci_lower}, \\val{results.primary_pooled.ci_upper}$] & "
        "\\val{results.primary_pooled.df_satt} & \\val{results.primary_pooled.p_value} \\\\\n"
        "95\\% Prediction Interval (New Effect) & \\val{results.primary_pooled.estimate} & --- & "
        "[$\\val{results.primary_pooled.pi_lower}, \\val{results.primary_pooled.pi_upper}$] & "
        "\\val{results.primary_pooled.df_satt} & --- \\\\\n"
        f"{base_3l_row}"
        f"{glmm_row}"
        "\\midrule\n"
        f"Between-Study Heterogeneity SD ($\\hat{{\\tau}}$) & \\val{{results.heterogeneity.tau}} & --- & {tau_ci_str} & --- & --- \\\\\n"
        f"Within-Study Heterogeneity SD ($\\hat{{\\omega}}$) & \\val{{results.heterogeneity.omega}} & --- & {omega_ci_str} & --- & --- \\\\\n"
        "Cochran's Homogeneity Test ($Q$) & \\val{results.heterogeneity.q_stat} & --- & --- & "
        f"\\val{{results.heterogeneity.q_df_count}} & {q_p_str} \\\\\n"
        "Between-Study Variance Share ($I^2_{\\mathrm{between}}$) & \\val{results.heterogeneity.i2_between_pct} & --- & --- & --- & --- \\\\\n"
        "Within-Study Variance Share ($I^2_{\\mathrm{within}}$) & \\val{results.heterogeneity.i2_within_pct} & --- & --- & --- & --- \\\\\n"
        "Total Relative Heterogeneity ($I^2_{\\mathrm{total}}$) & \\val{results.heterogeneity.i2_total_pct} & --- & --- & --- & --- \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\begin{flushleft}\\footnotesize \\textit{Note.} For primary CHE-CR2 $\\hat{\\mu}$ and the 95\\% prediction interval, degrees of freedom report Satterthwaite $df_{\\mathrm{Satt}}$; "
        "for the standard 3-level REML benchmark ($\\rho = 0$) and Cochran's $Q$, degrees of freedom report $M - 1$. Intervals for $\\hat{\\tau}$ and $\\hat{\\omega}$ are profile-likelihood 95\\% confidence bounds.\\end{flushleft}\n"
        "\\end{table}\n"
    )
    (tables_dir / "meta_tab2_primary_pooled.tex").write_text(tab2, encoding="utf-8")

    # Table 3: Mixed-Effects Meta-Regression, Joint Cell Means & Within/Between-Study Decomposition
    mod_rows_tex: list[str] = []
    for mod_key, m_obj in moderators.items():
        if not isinstance(m_obj, Mapping):
            continue
        m_title = _tex_escape(humanize_meta_token(mod_key))
        p_mod = f"results.moderators.{mod_key}"
        htz_df2_val = m_obj.get("htz_df2")
        htz_p_str = _fmt_p_cell(m_obj.get("htz_pvalue"), f"{p_mod}.htz_pvalue")
        htz_note = (
            f"CHE-CR2 HTZ $F(\\val{{{p_mod}.htz_df1}}, \\val{{{p_mod}.htz_df2}}) = \\val{{{p_mod}.htz_f_stat}}$, $p = {htz_p_str}$"
            if htz_df2_val is not None
            else f"CHE-CR2 HTZ $F = \\val{{{p_mod}.htz_f_stat}}$, $p = {htz_p_str}$"
        )
        if m_obj.get("naive_3level_f_stat") is not None:
            n3_p_str = _fmt_p_cell(m_obj.get("naive_3level_pvalue"), f"{p_mod}.naive_3level_pvalue")
            htz_note += (
                f"; $\\rho=0$ Model $F(\\val{{{p_mod}.naive_3level_df1}}, \\val{{{p_mod}.naive_3level_df2}}) = "
                f"\\val{{{p_mod}.naive_3level_f_stat}}$, $p = {n3_p_str}$"
            )
        if m_obj.get("rho0_cr2_f_stat") is not None and m_obj.get("che_model_f_stat") is not None:
            r0c_p = _fmt_p_cell(m_obj.get("rho0_cr2_pvalue"), f"{p_mod}.rho0_cr2_pvalue")
            cm_p = _fmt_p_cell(m_obj.get("che_model_pvalue"), f"{p_mod}.che_model_pvalue")
            htz_note += (
                f"; $\\rho=0$ CR2 $p = {r0c_p}$; CHE Model $p = {cm_p}$"
            )
        mod_rows_tex.append(
            f"\\multicolumn{{6}}{{l}}{{\\textit{{{m_title} ($K = \\val{{{p_mod}.k_studies_count}}$, "
            f"$M = \\val{{{p_mod}.m_effects_count}}$; {htz_note})}}}} \\\\"
        )
        terms = m_obj.get("terms") or []
        for idx_t, t_obj in enumerate(terms):
            if not isinstance(t_obj, Mapping):
                continue
            t_lbl = _tex_escape(humanize_meta_token(t_obj.get("term"), context_mod=str(mod_key)))
            dag = "$^\\dagger$" if t_obj.get("low_df_flag") else ""
            pt = f"{p_mod}.terms.{idx_t}"
            tp_str = _fmt_p_cell(t_obj.get("p_value"), f"{pt}.p_value")
            mod_rows_tex.append(
                f"\\quad {t_lbl} & \\val{{{pt}.estimate}} & \\val{{{pt}.se_cr2}} & "
                f"[$\\val{{{pt}.ci_lower}}, \\val{{{pt}.ci_upper}}$] & "
                f"\\val{{{pt}.df_satt}}{dag} & {tp_str} \\\\"
            )
        jcells = (
            m_obj.get("joint_cell_means")
            if isinstance(m_obj.get("joint_cell_means"), Sequence)
            and not isinstance(m_obj.get("joint_cell_means"), (str, bytes))
            else []
        )
        if jcells:
            for idx_j, jc_obj in enumerate(jcells):
                if not isinstance(jc_obj, Mapping):
                    continue
                jc_lbl = _tex_escape(humanize_meta_token(jc_obj.get("level"), context_mod=str(mod_key)))
                dag_j = "$^\\dagger$" if jc_obj.get("low_df_flag") else ""
                pjc = f"{p_mod}.joint_cell_means.{idx_j}"
                jp_str = _fmt_p_cell(jc_obj.get("p_value"), f"{pjc}.p_value")
                mod_rows_tex.append(
                    f"\\quad \\textit{{Joint Mean:}} {jc_lbl} ($K=\\val{{{pjc}.k_studies_count}}, M=\\val{{{pjc}.m_effects_count}}$) & "
                    f"\\val{{{pjc}.estimate}} & \\val{{{pjc}.se_cr2}} & "
                    f"[$\\val{{{pjc}.ci_lower}}, \\val{{{pjc}.ci_upper}}$] & "
                    f"\\val{{{pjc}.df_satt}}{dag_j} & {jp_str} \\\\"
                )
        wb_list = (
            m_obj.get("within_between_decomposition")
            if isinstance(m_obj.get("within_between_decomposition"), Sequence)
            and not isinstance(m_obj.get("within_between_decomposition"), (str, bytes))
            else []
        )
        if wb_list:
            for idx_w, wb_obj in enumerate(wb_list):
                if not isinstance(wb_obj, Mapping):
                    continue
                w_lbl = _tex_escape(humanize_meta_token(wb_obj.get("term"), context_mod=str(mod_key)))
                pwb = f"{p_mod}.within_between_decomposition.{idx_w}"
                dag_w = "$^\\dagger$" if (wb_obj.get("df_satt") is not None and float(wb_obj["df_satt"]) < 4.0) else ""
                wp_str = _fmt_p_cell(wb_obj.get("p_value"), f"{pwb}.p_value")
                mod_rows_tex.append(
                    f"\\quad \\textit{{Contextual Decomp.:}} {w_lbl} & \\val{{{pwb}.estimate}} & \\val{{{pwb}.se_cr2}} & "
                    f"[$\\val{{{pwb}.ci_lower}}, \\val{{{pwb}.ci_upper}}$] & "
                    f"\\val{{{pwb}.df_satt}}{dag_w} & {wp_str} \\\\"
                )
        sc_list = (
            m_obj.get("single_cluster_levels")
            if isinstance(m_obj.get("single_cluster_levels"), Sequence)
            and not isinstance(m_obj.get("single_cluster_levels"), (str, bytes))
            else []
        )
        for idx_sc, sc_obj in enumerate(sc_list):
            if not isinstance(sc_obj, Mapping):
                continue
            sc_lbl = _tex_escape(humanize_meta_token(sc_obj.get("level"), context_mod=str(mod_key)))
            psc = f"{p_mod}.single_cluster_levels.{idx_sc}"
            mod_rows_tex.append(
                f"\\quad \\textit{{Single-Cluster Descriptive:}} {sc_lbl} ($K=1, M=\\val{{{psc}.m_effects_count}}$) & "
                f"\\val{{{psc}.estimate}} & --- & [Range: $\\val{{{psc}.min_yi}}, \\val{{{psc}.max_yi}}$] & --- & --- \\\\"
            )

    if not mod_rows_tex:
        mod_rows_tex.append(
            "Intercept-Only Null Moderation Baseline & \\val{results.primary_pooled.estimate} & "
            "\\val{results.primary_pooled.se} & "
            "[$\\val{results.primary_pooled.ci_lower}, \\val{results.primary_pooled.ci_upper}$] & "
            "\\val{results.primary_pooled.df_satt} & \\val{results.primary_pooled.p_value} \\\\"
        )

    tab3 = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Mixed-Effects Meta-Regression, Joint Cell Means, and Within- Versus Between-Study Decomposition With CR2 Small-Sample Inference}\n"
        "\\label{tab:meta_tab3}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lrrrrr}\n"
        "\\toprule\n"
        "Moderator / Regression Contrast & $\\hat{\\beta}$ / Mean & $SE_{\\mathrm{CR2}}$ & 95\\% CI & $df_{\\mathrm{Satt}}$ & $p$ \\\\\n"
        "\\midrule\n"
        + "\n".join(mod_rows_tex)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\begin{flushleft}\\footnotesize \\textit{Note.} $^\\dagger$Contrasts or omnibus HTZ tests with Satterthwaite $df_{\\mathrm{Satt}} < 4.0$ (including $df_2 < 1$) lack valid small-sample asymptotic calibration and are reported strictly descriptively "
        "(Tanner-Smith \\& Tipton, 2014; Pustejovsky \\& Tipton, 2022). Joint cell means share pooled $(\\hat{\\tau}^2, \\hat{\\omega}^2)$ components, whereas Table~1 Panel~B fits separate subgroup models.\\end{flushleft}\n"
        "\\end{table}\n"
    )
    (tables_dir / "meta_tab3_moderators.tex").write_text(tab3, encoding="utf-8")

    # Table 4: Publication-Bias Sensitivity Battery, rho-Sensitivity & Study-Level Leave-One-Out
    pr_egger = ((results.get("publication_bias") or {}).get("pustejovsky_rodgers_egger") or {})
    s3_obj = ((results.get("publication_bias") or {}).get("vevea_hedges_3psm") or {})
    has_arm_n = bool(pr_egger.get("used_modified_precision"))
    egger_lbl = (
        "Pustejovsky--Rodgers Modified Egger Slope ($W_i^*$)"
        if has_arm_n
        else "CR2 Egger Precision-Asymmetry Slope ($SE_i$)"
    )
    pp_lbl = (
        "Variance-Stabilized PET--PEESE Adjusted Estimate"
        if has_arm_n
        else "CR2 PET--PEESE Adjusted Estimate"
    )
    s3_boot_rows = ""
    if s3_obj.get("ci_lower_cluster_boot") is not None:
        wt_boot = (
            "[$\\val{results.publication_bias.vevea_hedges_3psm.selection_weight_ci_lower_boot}, "
            "\\val{results.publication_bias.vevea_hedges_3psm.selection_weight_ci_upper_boot}$]"
            if s3_obj.get("selection_weight_ci_lower_boot") is not None
            else "---"
        )
        s3_boot_rows = (
            "\\quad 3PSM Unadjusted Independence ML Baseline & "
            "\\val{results.publication_bias.vevea_hedges_3psm.unadjusted_ml_estimate} & "
            "\\val{results.publication_bias.vevea_hedges_3psm.unadjusted_ml_se} & --- & --- \\\\\n"
            "\\quad 3PSM Study-Cluster Bootstrap ($B = 400$) & "
            "\\val{results.publication_bias.vevea_hedges_3psm.estimate} & "
            "\\val{results.publication_bias.vevea_hedges_3psm.se_cluster_boot} & "
            "[$\\val{results.publication_bias.vevea_hedges_3psm.ci_lower_cluster_boot}, "
            "\\val{results.publication_bias.vevea_hedges_3psm.ci_upper_cluster_boot}$] & "
            f"$\\hat{{\\delta}} = \\val{{results.publication_bias.vevea_hedges_3psm.selection_weight_nonaffirmative}}$ {wt_boot} \\\\\n"
        )
    na_row = ""
    if mv.get("nonaffirmative_estimate") is not None:
        na_row = (
            "Mathur--VanderWeele Non-Affirmative Subset ($\\hat{\\mu}_{\\mathrm{non\\text{-}aff}}$) & "
            "\\val{results.publication_bias.mathur_vanderweele.nonaffirmative_estimate} & "
            "\\val{results.publication_bias.mathur_vanderweele.nonaffirmative_se} & "
            "[$\\val{results.publication_bias.mathur_vanderweele.nonaffirmative_ci_lower}, "
            "\\val{results.publication_bias.mathur_vanderweele.nonaffirmative_ci_upper}$] & "
            "$K = \\val{results.publication_bias.mathur_vanderweele.k_nonaffirmative_studies_count}, "
            "M = \\val{results.publication_bias.mathur_vanderweele.n_nonaffirmative_effects_count}$ \\\\\n"
        )
    eta_rows = ""
    eta_grid_list = mv.get("eta_grid") if isinstance(mv.get("eta_grid"), Sequence) else []
    for idx_e, e_obj in enumerate(eta_grid_list):
        if not isinstance(e_obj, Mapping):
            continue
        pe = f"results.publication_bias.mathur_vanderweele.eta_grid.{idx_e}"
        eta_rows += (
            f"\\quad CHE-Anchored IPW Attenuation ($\\eta = \\val{{{pe}.eta}}$) & "
            f"\\val{{{pe}.estimate}} & \\val{{{pe}.se_cr2}} & "
            f"[$\\val{{{pe}.ci_lower}}, \\val{{{pe}.ci_upper}}$] & "
            f"$df_{{\\mathrm{{Satt}}}} = \\val{{{pe}.df_satt}}$ \\\\\n"
        )
    sval_cell = (
        "\\val{results.publication_bias.mathur_vanderweele.s_value_point}"
        if mv.get("s_value_point") is not None
        else "Point Est. Robust ($\\forall \\eta \\ge 1$)"
    )
    sval_ci_cell = (
        "$s_{\\mathrm{CI}} = \\val{results.publication_bias.mathur_vanderweele.s_value_ci}$"
        if mv.get("s_value_ci") is not None
        else "CI Limit Robust"
    )

    rho_rows: list[str] = []
    for idx_r, r_obj in enumerate(rho_sweep):
        if not isinstance(r_obj, Mapping):
            continue
        pr = f"results.rho_sensitivity.{idx_r}"
        rho_rows.append(
            f"Working Covariance $\\rho = \\val{{{pr}.rho}}$ ($df_{{\\mathrm{{Satt}}}}=\\val{{{pr}.df_satt}}$) & \\val{{{pr}.estimate}} & "
            f"\\val{{{pr}.se_cr2}} & [$\\val{{{pr}.ci_lower}}, \\val{{{pr}.ci_upper}}$] & "
            f"$\\hat{{\\tau}}=\\val{{{pr}.tau}}, \\hat{{\\omega}}=\\val{{{pr}.omega}}$ \\\\"
        )

    tab4 = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Publication-Bias Sensitivity Battery, Working-Covariance Sweep, and Leave-One-Out Stability}\n"
        "\\label{tab:meta_tab4}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lrrrr}\n"
        "\\toprule\n"
        "Diagnostic / Sensitivity Specification & Estimate / Slope & $SE$ & 95\\% CI / Range & $p$ / Components \\\\\n"
        "\\midrule\n"
        "\\multicolumn{5}{l}{\\textit{Panel A: Small-Study Asymmetry and Selection-Model Sensitivity}} \\\\\n"
        f"{egger_lbl} & "
        "\\val{results.publication_bias.pustejovsky_rodgers_egger.slope} & "
        "\\val{results.publication_bias.pustejovsky_rodgers_egger.slope_se_cr2} & "
        "Intercept: \\val{results.publication_bias.pustejovsky_rodgers_egger.intercept} & "
        "\\val{results.publication_bias.pustejovsky_rodgers_egger.slope_pvalue} \\\\\n"
        "Vevea--Hedges 3-Parameter Selection Model (3PSM) & "
        "\\val{results.publication_bias.vevea_hedges_3psm.estimate} & "
        "\\val{results.publication_bias.vevea_hedges_3psm.se} & "
        "[$\\val{results.publication_bias.vevea_hedges_3psm.ci_lower}, \\val{results.publication_bias.vevea_hedges_3psm.ci_upper}$] & "
        "LRT $p = \\val{results.publication_bias.vevea_hedges_3psm.lrt_pvalue}$ \\\\\n"
        f"{s3_boot_rows}"
        f"{pp_lbl} & "
        "\\val{results.publication_bias.pet_peese.estimate} & "
        "\\val{results.publication_bias.pet_peese.se_cr2} & "
        "[$\\val{results.publication_bias.pet_peese.ci_lower}, \\val{results.publication_bias.pet_peese.ci_upper}$] & "
        "\\val{results.publication_bias.pet_peese.p_value} \\\\\n"
        f"{na_row}"
        f"Mathur--VanderWeele Selection Ratios ($s_{{\\mathrm{{point}}}} / s_{{\\mathrm{{CI}}}}$) & {sval_cell} & --- & "
        f"{sval_ci_cell} & Affirmative $M = \\val{{results.publication_bias.mathur_vanderweele.n_affirmative_effects_count}}$ \\\\\n"
        f"{eta_rows}"
        "\\midrule\n"
        "\\multicolumn{5}{l}{\\textit{Panel B: Working-Covariance $\\rho$ Sweep \\& Study-Level Influence}} \\\\\n"
        + "\n".join(rho_rows)
        + "\nStudy-Level Leave-One-Out Range ($\\hat{\\mu}_{(-k)}$) & \\val{results.primary_pooled.estimate} & --- & "
        "[$\\val{results.leave_one_out.min_estimate}, \\val{results.leave_one_out.max_estimate}$] & "
        "Max Cook's $D = \\val{results.leave_one_out.max_cooks_d}$ \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\begin{flushleft}\\footnotesize \\textit{Note.} Selective reporting is evaluated jointly across small-study precision regression, step-function selection weights (with $B=400$ study-cluster bootstrap confidence bounds), "
        "selection-ratio attenuation ($s_{\\mathrm{point}}$ and $s_{\\mathrm{CI}}$), and worst-case non-affirmative pooling.\\end{flushleft}\n"
        "\\end{table}\n"
    )
    (tables_dir / "meta_tab4_bias_sensitivity.tex").write_text(tab4, encoding="utf-8")

    out_specs = [
        {"display_id": "meta_tab1", "table_number": "Table 1", "path": "tables/meta_tab1_characteristics.tex"},
        {"display_id": "meta_tab2", "table_number": "Table 2", "path": "tables/meta_tab2_primary_pooled.tex"},
        {"display_id": "meta_tab3", "table_number": "Table 3", "path": "tables/meta_tab3_moderators.tex"},
        {"display_id": "meta_tab4", "table_number": "Table 4", "path": "tables/meta_tab4_bias_sensitivity.tex"},
    ]

    # Table 5: Complete Primary-Study Characteristics & Multilevel Weighting Audit (when K <= 35)
    st_aggs = [s for s in (results.get("study_level_aggregates") or []) if isinstance(s, Mapping)]
    if st_aggs and len(st_aggs) <= 35 and st_aggs[0].get("m_effects_count") is not None:
        st_rows: list[str] = []
        for idx_s, s_obj in enumerate(st_aggs):
            ps = f"results.study_level_aggregates.{idx_s}"
            sid_lbl = _tex_escape(humanize_meta_token(s_obj.get("study_id")))
            pub_l = _tex_escape(str(s_obj.get("pubstatus_label") or "---"))
            sub_l = _tex_escape(str(s_obj.get("subtype_mix") or "---"))
            yr_cell = f"\\val{{{ps}.year_centered}}" if s_obj.get("year_centered") is not None else "---"
            neg_star = "$^*$" if s_obj.get("has_negative_pure_cs_weight") else ""
            st_rows.append(
                f"{sid_lbl} & \\val{{{ps}.m_effects_count}} & {pub_l} & {yr_cell} & {sub_l} & "
                f"[$\\val{{{ps}.min_yi}}, \\val{{{ps}.max_yi}}$] & \\val{{{ps}.yi_iv_convex}} & "
                f"\\val{{{ps}.yi}} ($\\val{{{ps}.sei}}$) & \\val{{{ps}.yi_pure_cs_gls}}{neg_star} & "
                f"\\val{{{ps}.weight_pct}} \\\\"
            )
        tab5 = (
            "\\begin{table}[htbp]\n"
            "\\centering\n"
            "\\caption{Primary-Study Characteristics, Subtype Composition, and Multilevel Aggregation Weight Audit}\n"
            "\\label{tab:meta_tab5_studies}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{lrrrlrrrrr}\n"
            "\\toprule\n"
            "Study & $m_i$ & Status & Year$_{\\mathrm{c}}$ & Subtype Mix ($m$) & Constituent $g$ Range & Convex IV $\\bar{g}_i$ & CHE-Marginal $\\bar{g}_i$ ($SE$) & Pure CS-GLS $\\bar{g}_i$ & Wt.\\% \\\\\n"
            "\\midrule\n"
            + "\n".join(st_rows)
            + "\n\\bottomrule\n"
            "\\end{tabular}%\n"
            "}\n"
            "\\begin{flushleft}\\footnotesize \\textit{Note.} Year$_{\\mathrm{c}}$ denotes mean-centered publication year. "
            "CHE-Marginal $\\bar{g}_i$ aggregates within-study effects using simplex-constrained convex weights on $\\mathbf{V}_{i,\\mathrm{CHE}} = \\mathbf{S}_i(\\rho) + \\hat{\\omega}^2\\mathbf{I}_{m_i}$ ($\\mathbf{w}_i \\ge \\mathbf{0}, \\mathbf{1}^\\top\\mathbf{w}_i = 1$). "
            "$^*$Pure sampling-covariance CS-GLS ($\\omega^2 = 0$) assigns negative weights when $m_i$ is large and sampling variances $v_{ij}$ are highly unequal (Hedges et al., 2010), motivating CHE-marginal study summaries.\\end{flushleft}\n"
            "\\end{table}\n"
        )
        (tables_dir / "meta_tab5_studies.tex").write_text(tab5, encoding="utf-8")
        out_specs.append(
            {"display_id": "meta_tab5", "table_number": "Table 5", "path": "tables/meta_tab5_studies.tex"}
        )

    return out_specs


def _build_tables_masem(results: Mapping[str, Any], tables_dir: Path) -> list[dict[str, Any]]:
    pairs = ((results.get("stage1_pooled_correlations") or {}).get("pairs") or {})
    paths = ((results.get("stage2_wls_fit") or {}).get("paths") or [])

    pair_rows: list[str] = []
    for pkey, pobj in pairs.items():
        if not isinstance(pobj, Mapping):
            continue
        lbl = f"{_tex_escape(humanize_meta_token(pobj.get('var1')))} -- {_tex_escape(humanize_meta_token(pobj.get('var2')))}"
        pb = f"results.stage1_pooled_correlations.pairs.{pkey}"
        pair_rows.append(
            f"{lbl} & \\val{{{pb}.k_studies_count}} & \\val{{{pb}.n_total_count}} & "
            f"\\val{{{pb}.estimate}} & \\val{{{pb}.se}} & [$\\val{{{pb}.ci_lower}}, \\val{{{pb}.ci_upper}}$] \\\\"
        )

    tab1 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Stage 1 Multivariate Random-Effects Pooled Correlation Matrix and Pairwise Study Coverage}\n"
        "\\label{tab:meta_tab1}\n"
        "\\begin{tabular}{lrrrrr}\\toprule\n"
        "Construct Pair & Studies ($K_{ij}$) & Sample ($N_{ij}$) & Pooled $\\hat{r}$ & $SE$ & 95\\% CI \\\\\n"
        "\\midrule\n" + "\n".join(pair_rows) + "\n\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab1_characteristics.tex").write_text(tab1, encoding="utf-8")

    direct_rows: list[str] = []
    indirect_rows: list[str] = []
    for idx_p, po in enumerate(paths):
        if not isinstance(po, Mapping):
            continue
        pp = f"results.stage2_wls_fit.paths.{idx_p}"
        op = str(po.get("op") or "~")
        if op == ":=":
            lbl = _tex_escape(humanize_meta_token(po.get("lhs")))
            indirect_rows.append(
                f"{lbl} & \\val{{{pp}.estimate}} & \\val{{{pp}.se}} & "
                f"[$\\val{{{pp}.mc_ci_lower}}, \\val{{{pp}.mc_ci_upper}}$] & \\val{{{pp}.p_value}} \\\\"
            )
        else:
            lbl = f"{_tex_escape(humanize_meta_token(po.get('rhs')))} $\\rightarrow$ {_tex_escape(humanize_meta_token(po.get('lhs')))}"
            direct_rows.append(
                f"{lbl} & \\val{{{pp}.estimate}} & \\val{{{pp}.se}} & "
                f"[$\\val{{{pp}.ci_lower}}, \\val{{{pp}.ci_upper}}$] & \\val{{{pp}.p_value}} \\\\"
            )

    tab2 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Stage 2 Cheung WLS Structural Equation Path Estimates and Global Fit Indices}\n"
        "\\label{tab:meta_tab2}\n"
        "\\begin{tabular}{lrrrr}\\toprule\n"
        "Structural Path / Fit Index & Estimate & $SE_{\\mathrm{WLS}}$ & 95\\% CI & $p$ \\\\\n\\midrule\n"
        + "\n".join(direct_rows)
        + "\n\\midrule\n"
        "Model $\\chi^2$ ($df = \\val{results.stage2_wls_fit.df_count}$) & \\val{results.stage2_wls_fit.chisq} & --- & "
        "CFI = \\val{results.stage2_wls_fit.cfi}, TLI = \\val{results.stage2_wls_fit.tli} & \\val{results.stage2_wls_fit.p_value} \\\\\n"
        "RMSEA / SRMR & \\val{results.stage2_wls_fit.rmsea} & --- & "
        "SRMR = \\val{results.stage2_wls_fit.srmr} & --- \\\\\n"
        "\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab2_primary_pooled.tex").write_text(tab2, encoding="utf-8")

    if not indirect_rows:
        indirect_rows = direct_rows[:1]
    tab3 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Indirect Mediation Decomposition With Monte Carlo 95\\% Confidence Intervals}\n"
        "\\label{tab:meta_tab3}\n"
        "\\begin{tabular}{lrrrr}\\toprule\n"
        "Mediated Pathway & Estimate & $SE$ & Monte Carlo 95\\% CI & $p$ \\\\\n\\midrule\n"
        + "\n".join(indirect_rows)
        + "\n\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab3_moderators.tex").write_text(tab3, encoding="utf-8")

    tab4 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Stage 1 Multivariate Heterogeneity and Sample-Size Weighting Diagnostics}\n"
        "\\label{tab:meta_tab4}\n"
        "\\begin{tabular}{lrr}\\toprule\n"
        "Diagnostic Quantity & Value & Reference / Degrees of Freedom \\\\\n\\midrule\n"
        "Included Primary Studies ($K$) & \\val{results.corpus_summary.k_studies_count} & Observed Pairs $M = \\val{results.corpus_summary.m_effects_count}$ \\\\\n"
        "Total Pooled Sample ($N_{\\mathrm{total}}$) & \\val{results.corpus_summary.n_total_count} & Harmonic $N = \\val{results.corpus_summary.n_harmonic_count}$ \\\\\n"
        "Stage 1 Correlation Heterogeneity ($\\hat{\\tau}$) & \\val{results.stage1_pooled_correlations.tau} & $Q = \\val{results.stage1_pooled_correlations.q_stat}$ ($p = \\val{results.stage1_pooled_correlations.q_pvalue}$) \\\\\n"
        "\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab4_bias_sensitivity.tex").write_text(tab4, encoding="utf-8")
    return [
        {"display_id": "meta_tab1", "table_number": "Table 1", "path": "tables/meta_tab1_characteristics.tex"},
        {"display_id": "meta_tab2", "table_number": "Table 2", "path": "tables/meta_tab2_primary_pooled.tex"},
        {"display_id": "meta_tab3", "table_number": "Table 3", "path": "tables/meta_tab3_moderators.tex"},
        {"display_id": "meta_tab4", "table_number": "Table 4", "path": "tables/meta_tab4_bias_sensitivity.tex"},
    ]


def _build_tables_nma(results: Mapping[str, Any], tables_dir: Path) -> list[dict[str, Any]]:
    edges = results.get("network_edges") or []
    contrasts = results.get("contrasts_vs_reference") or []
    nsplit = results.get("nodesplit") or []

    edge_rows = [
        f"{_tex_escape(humanize_meta_token(e.get('treat1')))} vs. {_tex_escape(humanize_meta_token(e.get('treat2')))} & "
        f"\\val{{results.network_edges.{i}.k_trials_count}} \\\\"
        for i, e in enumerate(edges)
        if isinstance(e, Mapping)
    ]
    tab1 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Network Meta-Analysis Corpus Summary and Direct Pairwise Trial Geometry}\n"
        "\\label{tab:meta_tab1}\n"
        "\\begin{tabular}{lr}\\toprule\n"
        "Network Component / Direct Comparison & Trials ($K$) \\\\\n\\midrule\n"
        "Total Randomized Trials ($K$) & \\val{results.corpus_summary.k_studies_count} \\\\\n"
        "Total Pairwise Contrasts ($M$) & \\val{results.corpus_summary.m_effects_count} \\\\\n"
        "Distinct Interventions / Study Designs & \\val{results.corpus_summary.n_treatments_count} / \\val{results.corpus_summary.n_designs_count} \\\\\n"
        "\\midrule\n" + "\n".join(edge_rows) + "\n\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab1_characteristics.tex").write_text(tab1, encoding="utf-8")

    c_rows: list[str] = []
    for i, c in enumerate(contrasts):
        if not isinstance(c, Mapping):
            continue
        pc = f"results.contrasts_vs_reference.{i}"
        t_lbl = _tex_escape(humanize_meta_token(c.get("treatment")))
        if c.get("treatment") == c.get("reference"):
            c_rows.append(f"{t_lbl} (Reference) & 0.00 & --- & --- & \\val{{{pc}.p_score}} \\\\")
        else:
            pi_str = (
                f"[$\\val{{{pc}.pi_lower}}, \\val{{{pc}.pi_upper}}$]"
                if c.get("pi_lower") is not None and c.get("pi_upper") is not None
                else "---"
            )
            c_rows.append(
                f"{t_lbl} & \\val{{{pc}.estimate}} ($\\val{{{pc}.se}}$) & "
                f"[$\\val{{{pc}.ci_lower}}, \\val{{{pc}.ci_upper}}$] & {pi_str} & \\val{{{pc}.p_score}} \\\\"
            )

    tab2 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Random-Effects Network Meta-Analysis Contrasts, 95\\% Prediction Intervals, and Frequentist $P$-Scores}\n"
        "\\label{tab:meta_tab2}\n"
        "\\begin{tabular}{lrrrr}\\toprule\n"
        "Intervention & Effect ($SE$) & 95\\% CI & 95\\% PI & $P$-Score \\\\\n\\midrule\n"
        + "\n".join(c_rows)
        + "\n\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab2_primary_pooled.tex").write_text(tab2, encoding="utf-8")

    ns_rows = [
        f"{_tex_escape(humanize_meta_token(r.get('comparison')))} & "
        f"\\val{{results.nodesplit.{i}.direct_estimate}} & \\val{{results.nodesplit.{i}.indirect_estimate}} & "
        f"\\val{{results.nodesplit.{i}.diff_estimate}} & \\val{{results.nodesplit.{i}.diff_pvalue}} \\\\"
        for i, r in enumerate(nsplit)
        if isinstance(r, Mapping)
    ] or ["Connected Star Network (No Closed Loops) & --- & --- & --- & --- \\\\"]

    tab3 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Local Node-Splitting Direct Versus Indirect Evidence Consistency Audit}\n"
        "\\label{tab:meta_tab3}\n"
        "\\begin{tabular}{lrrrr}\\toprule\n"
        "Comparison & Direct & Indirect & Difference & $p_{\\mathrm{diff}}$ \\\\\n\\midrule\n"
        + "\n".join(ns_rows)
        + "\n\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab3_moderators.tex").write_text(tab3, encoding="utf-8")

    tab4 = (
        "\\begin{table}[htbp]\\centering\\begin{threeparttable}\n"
        "\\caption{Global Design-by-Treatment Inconsistency and Network Heterogeneity Decomposition}\n"
        "\\label{tab:meta_tab4}\n"
        "\\begin{tabular}{lrrr}\\toprule\n"
        "Variance / Inconsistency Source & Statistic & $df$ & $p$ \\\\\n\\midrule\n"
        "Between-Trial Heterogeneity SD ($\\hat{\\tau}$) & \\val{results.heterogeneity_and_inconsistency.tau} & --- & "
        "$I^2 = \\val{results.heterogeneity_and_inconsistency.i2_total_pct}$ \\\\\n"
        "Total Network $Q$ & \\val{results.heterogeneity_and_inconsistency.q_total} & "
        "\\val{results.heterogeneity_and_inconsistency.q_total_df_count} & \\val{results.heterogeneity_and_inconsistency.q_total_pvalue} \\\\\n"
        "Within-Design Heterogeneity $Q$ & \\val{results.heterogeneity_and_inconsistency.q_within_designs} & --- & "
        "\\val{results.heterogeneity_and_inconsistency.q_within_pvalue} \\\\\n"
        "Between-Design Inconsistency $Q$ & \\val{results.heterogeneity_and_inconsistency.q_between_designs} & "
        "\\val{results.heterogeneity_and_inconsistency.q_between_df_count} & \\val{results.heterogeneity_and_inconsistency.q_between_pvalue} \\\\\n"
        "\\bottomrule\\end{tabular}\\end{threeparttable}\\end{table}\n"
    )
    (tables_dir / "meta_tab4_bias_sensitivity.tex").write_text(tab4, encoding="utf-8")
    return [
        {"display_id": "meta_tab1", "table_number": "Table 1", "path": "tables/meta_tab1_characteristics.tex"},
        {"display_id": "meta_tab2", "table_number": "Table 2", "path": "tables/meta_tab2_primary_pooled.tex"},
        {"display_id": "meta_tab3", "table_number": "Table 3", "path": "tables/meta_tab3_moderators.tex"},
        {"display_id": "meta_tab4", "table_number": "Table 4", "path": "tables/meta_tab4_bias_sensitivity.tex"},
    ]


# ---------------------------------------------------------------------------
# 2. Four Deterministic Vector PDFs (`figures/meta_fig1..4.pdf`)
# ---------------------------------------------------------------------------
def _apply_clean_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def render_prisma_2020_flow_pdf(
    prisma_flow: Mapping[str, Any],
    out_pdf: Path,
    *,
    input_regime: str = "",
    results: Mapping[str, Any] | None = None,
) -> None:
    """Render PRISMA 2020 search flow (Regime B) or honest Curated Data-Provenance Diagram (Regime A)."""
    _apply_clean_rc()
    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    eff_regime = str(input_regime or prisma_flow.get("input_regime") or (results or {}).get("input_regime") or "")
    ident = int(prisma_flow.get("identified_records", 0))
    dups = int(prisma_flow.get("duplicates_removed", 0)) + int(prisma_flow.get("automation_ineligible_removed", 0)) + int(prisma_flow.get("other_pre_screen_removed", 0))
    screened = int(prisma_flow.get("records_screened", 0))
    excl_ta = int(prisma_flow.get("excluded_title_abstract", 0))
    assessed = int(prisma_flow.get("full_text_assessed", 0))
    not_ret = int(prisma_flow.get("reports_not_retrieved", 0))
    excl_ft = int(prisma_flow.get("excluded_full_text_total", 0))
    inc_k = int(prisma_flow.get("included_studies_k", 0))
    inc_m = int(prisma_flow.get("included_effects_m", 0))

    def _draw_box(cx: float, cy: float, w: float, h: float, lines: Sequence[str], face: str = "#F4F7FA", edge: str = "#1F4E79") -> None:
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2.0, cy - h / 2.0),
            w,
            h,
            boxstyle="round,pad=0.6",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.2,
        )
        ax.add_patch(rect)
        n_l = len(lines)
        step = min(3.4, (h - 2.4) / max(n_l, 1))
        top_y = cy + 0.5 * (n_l - 1) * step
        for i_l, ln in enumerate(lines):
            ax.text(
                cx,
                top_y - i_l * step,
                ln,
                ha="center",
                va="center",
                fontsize=8.3 if i_l > 0 else 8.8,
                fontweight="bold" if i_l == 0 else "normal",
                color="#111111",
            )

    if eff_regime in {"curated_table", "onboarded_table"} and dups == 0 and excl_ta == 0 and excl_ft == 0:
        # Honest Curated Synthesis Data-Provenance & Multi-Level Structure Diagram (zero fake screening stages!)
        ds_id = humanize_meta_token((results or {}).get("dataset_id") or "Curated Corpus")
        n_mods = len((results or {}).get("moderators") or {})
        m_per_k = (inc_m / max(inc_k, 1)) if inc_k else 0.0
        _draw_box(28, 84, 44, 14, ["1. Curated Synthesis Corpus", f"{ds_id} (K = {inc_k:,} studies)"])
        _draw_box(28, 61, 44, 14, ["2. Multi-Level Effect Extraction", f"Nested contrasts M = {inc_m:,} (mean {m_per_k:.1f}/study)"])
        _draw_box(28, 38, 44, 14, ["3. Calculus & Polarity Audit", f"Effect sizes & variances verified; {n_mods} moderators"])
        _draw_box(
            28,
            15,
            44,
            14,
            ["4. Analytic CHE-CR2 Sample", f"Retained K = {inc_k:,} clusters | M = {inc_m:,} effects"],
            face="#EBF5EE",
            edge="#1B7837",
        )
        _draw_box(76, 84, 40, 14, ["Secondary Reanalysis Scope", "No new bibliographic search claimed"], face="#FFF8F4", edge="#B35806")
        _draw_box(76, 61, 40, 14, ["Dependence Structure", "Correlated outcomes nested in studies"], face="#FFF8F4", edge="#B35806")
        _draw_box(76, 38, 40, 15, ["Provenance Integrity", "100% row retention; 0 exclusions"], face="#FFF8F4", edge="#B35806")

        arrow_kw = dict(arrowstyle="-|>", color="#333333", lw=1.2, mutation_scale=11)
        for y_top, y_bot in ((76.4, 68.6), (53.4, 45.6), (30.4, 22.6)):
            ax.annotate("", xy=(28, y_bot), xytext=(28, y_top), arrowprops=arrow_kw)
        for y_mid in (84, 61, 38):
            ax.annotate("", xy=(55.2, y_mid), xytext=(50.6, y_mid), arrowprops=arrow_kw)

        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    reasons = prisma_flow.get("full_text_exclusion_reasons") or {}
    reason_lines: list[str] = []
    for rk, rv in list(reasons.items())[:3]:
        lbl = humanize_meta_token(rk)
        if len(lbl) > 28:
            lbl = lbl[:26] + ".."
        reason_lines.append(f"{lbl}: n = {int(rv)}")
    if not reason_lines:
        reason_lines.append(f"Ineligible / missing stats: n = {excl_ft}")

    # Left main column (cx = 28, w = 44)
    _draw_box(28, 84, 44, 14, ["1. Identification", f"Records identified (n = {ident:,})"])
    _draw_box(28, 61, 44, 14, ["2. Screening", f"Records screened (n = {screened:,})"])
    _draw_box(28, 38, 44, 14, ["3. Eligibility", f"Full-text assessed (n = {assessed:,})"])
    _draw_box(
        28,
        15,
        44,
        14,
        ["4. Included in Synthesis", f"Studies K = {inc_k:,} | Effects M = {inc_m:,}"],
        face="#EBF5EE",
        edge="#1B7837",
    )

    # Right exclusion column (cx = 76, w = 40)
    _draw_box(76, 84, 40, 14, ["Removed Before Screening", f"Duplicates / pre-screen (n = {dups:,})"], face="#FFF8F4", edge="#B35806")
    _draw_box(76, 61, 40, 14, ["Screening Exclusions", f"Title/abstract (n = {excl_ta:,}); unretrieved (n = {not_ret:,})"], face="#FFF8F4", edge="#B35806")
    _draw_box(76, 38, 40, 16, [f"Full-Text Excluded (n = {excl_ft:,})", *reason_lines[:2]], face="#FFF8F4", edge="#B35806")

    arrow_kw = dict(arrowstyle="-|>", color="#333333", lw=1.2, mutation_scale=11)
    for y_top, y_bot in ((76.4, 68.6), (53.4, 45.6), (30.4, 22.6)):
        ax.annotate("", xy=(28, y_bot), xytext=(28, y_top), arrowprops=arrow_kw)
    for y_mid in (84, 61, 38):
        ax.annotate("", xy=(55.2, y_mid), xytext=(50.6, y_mid), arrowprops=arrow_kw)

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _render_single_forest_panel(
    rows: Sequence[Mapping[str, Any]],
    out_pdf: Path,
    *,
    summary_diamond: Mapping[str, Any] | None,
    x_label: str,
    title_note: str,
) -> None:
    """Render one collision-free vector forest plot panel (`<= 40` rows)."""
    _apply_clean_rc()
    n_r = len(rows)
    total_slots = n_r + (2 if summary_diamond is not None else 0)
    fig_h = max(4.2, 0.31 * total_slots + 1.8)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))

    ests = [float(r["yi"]) for r in rows]
    los = [float(r["ci_lo"]) for r in rows]
    his = [float(r["ci_hi"]) for r in rows]
    wts = np.array([max(float(r.get("weight", 1.0)), 0.1) for r in rows], dtype=float)
    sizes = 28.0 + 70.0 * (wts / max(float(np.max(wts)), 1e-6))

    all_x = [*los, *his, 0.0]
    if summary_diamond is not None:
        all_x.extend([float(summary_diamond["ci_lower"]), float(summary_diamond["ci_upper"])])
        if summary_diamond.get("pi_lower") is not None and summary_diamond.get("pi_upper") is not None:
            all_x.extend([float(summary_diamond["pi_lower"]), float(summary_diamond["pi_upper"])])

    x_min_data = min(all_x)
    x_max_data = max(all_x)
    span = max(x_max_data - x_min_data, 0.6)
    plot_lo = x_min_data - 0.12 * span
    plot_hi = x_max_data + 0.12 * span
    p_span = plot_hi - plot_lo

    left_text_x = plot_lo - 0.56 * p_span
    right_text_x = plot_hi + 0.58 * p_span
    ax.set_xlim(left_text_x - 0.04 * p_span, right_text_x + 0.04 * p_span)
    ax.set_ylim(-1.2, total_slots + 1.2)
    ax.spines["left"].set_visible(False)
    ax.yaxis.set_visible(False)

    # Vertical null line clipped strictly to plotting zone
    ax.plot([0.0, 0.0], [-0.4, total_slots - 0.2], color="#777777", linestyle="--", linewidth=0.9, zorder=1)

    # Column headers at top
    hdr_y = total_slots + 0.55
    ax.text(left_text_x, hdr_y, "Primary Study / Unit", ha="left", va="center", fontweight="bold", fontsize=8.8)
    ax.text(0.5 * (plot_lo + plot_hi), hdr_y, title_note, ha="center", va="center", fontweight="bold", fontsize=8.8)
    ax.text(right_text_x, hdr_y, "Estimate [95% CI]", ha="right", va="center", fontweight="bold", fontsize=8.8)
    ax.plot([left_text_x, right_text_x], [total_slots + 0.05, total_slots + 0.05], color="#333333", linewidth=0.8)

    base_offset = 2 if summary_diamond is not None else 0
    for idx, r in enumerate(rows):
        y_pos = float(total_slots - 1 - idx)
        lbl = str(r["label"])
        if len(lbl) > 28:
            lbl = lbl[:26] + ".."
        est_i, lo_i, hi_i = float(r["yi"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.text(left_text_x, y_pos, lbl, ha="left", va="center", fontsize=8.2)
        ax.plot([lo_i, hi_i], [y_pos, y_pos], color="#1F4E79", linewidth=1.1, zorder=2)
        ax.scatter([est_i], [y_pos], s=float(sizes[idx]), marker="s", color="#0072B2", zorder=3)
        ax.text(right_text_x, y_pos, f"{est_i:.2f} [{lo_i:.2f}, {hi_i:.2f}]", ha="right", va="center", fontsize=8.1)

    if summary_diamond is not None and base_offset == 2:
        ax.plot([left_text_x, right_text_x], [1.45, 1.45], color="#555555", linewidth=0.7)
        y_sum = 0.55
        mu_s = float(summary_diamond["estimate"])
        lo_s = float(summary_diamond["ci_lower"])
        hi_s = float(summary_diamond["ci_upper"])
        pi_l = summary_diamond.get("pi_lower")
        pi_u = summary_diamond.get("pi_upper")

        # Outer 95% Prediction Interval dashed whiskers with end caps
        if pi_l is not None and pi_u is not None:
            pil_f, piu_f = float(pi_l), float(pi_u)
            ax.plot([pil_f, piu_f], [y_sum, y_sum], color="#D55E00", linestyle="--", linewidth=1.25, zorder=2)
            ax.plot([pil_f, pil_f], [y_sum - 0.22, y_sum + 0.22], color="#D55E00", linewidth=1.2, zorder=2)
            ax.plot([piu_f, piu_f], [y_sum - 0.22, y_sum + 0.22], color="#D55E00", linewidth=1.2, zorder=2)

        poly = mpatches.Polygon(
            [(lo_s, y_sum), (mu_s, y_sum + 0.34), (hi_s, y_sum), (mu_s, y_sum - 0.34)],
            closed=True,
            facecolor="#009E73",
            edgecolor="#005A40",
            linewidth=1.1,
            zorder=4,
        )
        ax.add_patch(poly)
        sum_lbl = "Pooled RE/CHE Diamond (+ 95% PI)" if (pi_l is not None) else "Pooled Summary Estimate"
        ax.text(left_text_x, y_sum, sum_lbl, ha="left", va="center", fontweight="bold", fontsize=8.4)
        ax.text(right_text_x, y_sum, f"{mu_s:.2f} [{lo_s:.2f}, {hi_s:.2f}]", ha="right", va="center", fontweight="bold", fontsize=8.3)

    # Restrict x-axis ticks strictly to `[plot_lo, plot_hi]` so tick labels stay inside center zone
    ticks = np.linspace(plot_lo + 0.08 * p_span, plot_hi - 0.08 * p_span, 5)
    if plot_lo < 0.0 < plot_hi and all(abs(t) > 0.12 * p_span for t in ticks):
        ticks = np.sort(np.append(ticks[:4], 0.0))
    ax.set_xticks([round(float(t), 2) for t in ticks])
    ax.set_xlabel(x_label, fontsize=8.8)

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def render_forest_with_pagination(
    run_dir: Path,
    results: Mapping[str, Any],
    fig_dir: Path,
) -> list[str]:
    """Render `figures/meta_fig2_forest.pdf` + paginated appendix panels when `M > 40`."""
    mode = str(results.get("synthesis_mode") or "pairwise_che")
    appendix_rels: list[str] = []

    if mode == "nma":
        contrasts = [c for c in (results.get("contrasts_vs_reference") or []) if isinstance(c, Mapping)]
        ref_name = humanize_meta_token((results.get("corpus_summary") or {}).get("reference_treatment") or "Reference")
        rows_nma = []
        for c in contrasts:
            tr = str(c.get("treatment"))
            if tr == c.get("reference"):
                continue
            rows_nma.append(
                {
                    "label": humanize_meta_token(tr),
                    "yi": float(c["estimate"]),
                    "ci_lo": float(c["ci_lower"]),
                    "ci_hi": float(c["ci_upper"]),
                    "weight": max(float(c.get("p_score") or 0.5) * 100.0, 10.0),
                }
            )
        _render_single_forest_panel(
            rows_nma,
            fig_dir / "meta_fig2_forest.pdf",
            summary_diamond=None,
            x_label=f"Random-Effects Treatment Contrast vs. {ref_name}",
            title_note="Network Meta-Analysis Contrasts",
        )
        return appendix_rels

    if mode == "masem":
        pairs = list(((results.get("stage1_pooled_correlations") or {}).get("pairs") or {}).values())
        rows_m = [
            {
                "label": f"{humanize_meta_token(p['var1'])} - {humanize_meta_token(p['var2'])}",
                "yi": float(p["estimate"]),
                "ci_lo": float(p["ci_lower"]),
                "ci_hi": float(p["ci_upper"]),
                "weight": float(p.get("n_total_count") or 100.0),
            }
            for p in pairs
            if isinstance(p, Mapping)
        ]
        _render_single_forest_panel(
            rows_m,
            fig_dir / "meta_fig2_forest.pdf",
            summary_diamond=None,
            x_label="Stage 1 Pooled Correlation (r)",
            title_note="Pooled Pairwise Correlations",
        )
        return appendix_rels

    # Engine 1 (`pairwise_che`)
    prep_csv = run_dir / "meta_prepared_effects.csv"
    df = pd.read_csv(prep_csv) if prep_csv.is_file() else pd.DataFrame()
    prim = dict(results.get("primary_pooled") or {})
    aggs = [a for a in (results.get("study_level_aggregates") or []) if isinstance(a, Mapping)]

    all_effect_rows: list[dict[str, Any]] = []
    if not df.empty:
        for r in df.itertuples(index=False):
            yi_v = float(getattr(r, "yi"))
            se_v = math.sqrt(float(getattr(r, "vi")))
            sid = humanize_meta_token(getattr(r, "study_id"))
            eid = str(getattr(r, "es_id", ""))
            lbl = f"{sid} ({eid})" if len(df) > df["study_id"].nunique() else sid
            all_effect_rows.append(
                {
                    "label": lbl.replace("_", "-"),
                    "yi": yi_v,
                    "ci_lo": yi_v - 1.96 * se_v,
                    "ci_hi": yi_v + 1.96 * se_v,
                    "weight": 1.0 / max(se_v * se_v, 1e-4),
                }
            )

    if len(all_effect_rows) <= 40 and all_effect_rows:
        _render_single_forest_panel(
            all_effect_rows,
            fig_dir / "meta_fig2_forest.pdf",
            summary_diamond=prim,
            x_label="Effect Size & 95% Prediction Interval",
            title_note="Forest Plot & 95% PI",
        )
    else:
        # Main-text figure plots study-level precision-aggregated effects (<= 38 studies per panel)
        agg_rows = [
            {
                "label": humanize_meta_token(a["study_id"]),
                "yi": float(a["yi"]),
                "ci_lo": float(a["yi"]) - 1.96 * float(a["sei"]),
                "ci_hi": float(a["yi"]) + 1.96 * float(a["sei"]),
                "weight": float(a.get("weight_pct") or 1.0),
            }
            for a in aggs[:38]
        ]
        _render_single_forest_panel(
            agg_rows,
            fig_dir / "meta_fig2_forest.pdf",
            summary_diamond=prim,
            x_label="Study-Aggregated Effect Size [95% CI] & Summary 95% PI",
            title_note="Study-Level Forest & 95% PI",
        )
        # Paginate 100% of individual effect sizes into appendix continuation panels (`<= 34` rows/page)
        page_sz = 34
        for p_idx, start_i in enumerate(range(0, len(all_effect_rows), page_sz), start=1):
            chunk = all_effect_rows[start_i : start_i + page_sz]
            rel_name = f"figures/meta_fig_a1_forest_p{p_idx}.pdf"
            _render_single_forest_panel(
                chunk,
                run_dir / rel_name,
                summary_diamond=(prim if start_i + page_sz >= len(all_effect_rows) else None),
                x_label="Primary Effect Size [95% CI]",
                title_note=f"Effects {start_i + 1}-{start_i + len(chunk)} of {len(all_effect_rows)}",
            )
            appendix_rels.append(rel_name)

    return appendix_rels


def render_mode_figure3_pdf(run_dir: Path, results: Mapping[str, Any], out_pdf: Path) -> None:
    """Render Contour-Enhanced Funnel (Engine 1), Correlation+Path (Engine 2), or Network+Rank (Engine 3)."""
    _apply_clean_rc()
    mode = str(results.get("synthesis_mode") or "pairwise_che")

    if mode == "pairwise_che":
        prep_csv = run_dir / "meta_prepared_effects.csv"
        df = pd.read_csv(prep_csv)
        yi = df["yi"].to_numpy(dtype=float)
        se = np.sqrt(df["vi"].to_numpy(dtype=float))
        mu_hat = float((results.get("primary_pooled") or {}).get("estimate") or np.mean(yi))

        fig, ax = plt.subplots(figsize=(7.6, 5.3))
        max_se = max(float(np.max(se)) * 1.14, 0.25)
        se_grid = np.linspace(0.0, max_se, 200)
        x_lim = max(float(np.max(np.abs(yi))) * 1.18, 2.75 * max_se, abs(mu_hat) + 2.1 * max_se)

        # Significance contour zones around null (0)
        ax.fill_betweenx(se_grid, -1.645 * se_grid, 1.645 * se_grid, color="#FFFFFF", zorder=0, label="p > .10")
        ax.fill_betweenx(se_grid, -1.960 * se_grid, -1.645 * se_grid, color="#E2E8F0", zorder=1, label=".05 < p <= .10")
        ax.fill_betweenx(se_grid, 1.645 * se_grid, 1.960 * se_grid, color="#E2E8F0", zorder=1)
        ax.fill_betweenx(se_grid, -2.576 * se_grid, -1.960 * se_grid, color="#CBD5E1", zorder=1, label=".01 < p <= .05")
        ax.fill_betweenx(se_grid, 1.960 * se_grid, 2.576 * se_grid, color="#CBD5E1", zorder=1)
        ax.set_facecolor("#94A3B8")

        # Pseudo 95% CI funnel around RE/CHE pooled estimate
        ax.plot([mu_hat, mu_hat], [0.0, max_se], color="#D55E00", linestyle="--", linewidth=1.3, label="Pooled Estimate", zorder=3)
        ax.plot(mu_hat - 1.96 * se_grid, se_grid, color="#D55E00", linestyle=":", linewidth=1.0, zorder=3)
        ax.plot(mu_hat + 1.96 * se_grid, se_grid, color="#D55E00", linestyle=":", linewidth=1.0, zorder=3)

        ax.scatter(yi, se, s=30, color="#0072B2", edgecolor="#FFFFFF", linewidth=0.5, zorder=4, label="Observed Effects")
        ax.set_xlim(-x_lim, x_lim)
        ax.set_ylim(max_se, 0.0)
        ax.set_xlabel("Harmonized Effect Size", fontsize=9.0)
        ax.set_ylabel("Standard Error", fontsize=9.0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=8.0)
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    if mode == "masem":
        s1 = results.get("stage1_pooled_correlations") or {}
        c_names = [str(c) for c in ((results.get("corpus_summary") or {}).get("construct_names") or [])]
        r_mat = np.asarray(s1.get("R_hat") or np.eye(len(c_names)), dtype=float)
        paths = [p for p in ((results.get("stage2_wls_fit") or {}).get("paths") or []) if isinstance(p, Mapping) and p.get("op") == "~"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"wspace": 0.62})
        im = ax1.imshow(r_mat, vmin=-1.0, vmax=1.0, cmap="coolwarm")
        short_lbls = [humanize_meta_token(c)[:14] for c in c_names]
        ax1.set_xticks(range(len(c_names)))
        ax1.set_xticklabels(short_lbls, rotation=20, ha="right", fontsize=8.0)
        ax1.set_yticks(range(len(c_names)))
        ax1.set_yticklabels(short_lbls, fontsize=8.0)
        for i in range(len(c_names)):
            for j in range(len(c_names)):
                ax1.text(j, i, f"{r_mat[i, j]:.2f}", ha="center", va="center", fontsize=8.2, color="#111111")
        ax1.set_title("A. Stage 1 Pooled Correlations", fontsize=9.2, fontweight="bold", pad=10)
        fig.colorbar(im, ax=ax1, orientation="horizontal", fraction=0.05, pad=0.22)

        # Panel B: Clean horizontal bar/dot display of Stage 2 WLS structural paths & 95% CIs (zero overlap!)
        ax2.axvline(0.0, color="#777777", linestyle="--", linewidth=0.9)
        y_idx = np.arange(len(paths))
        for idx_p, p_obj in enumerate(paths):
            est_p = float(p_obj["estimate"])
            lo_p = float(p_obj["ci_lower"])
            hi_p = float(p_obj["ci_upper"])
            ax2.plot([lo_p, hi_p], [idx_p, idx_p], color="#1F4E79", linewidth=1.6)
            ax2.scatter([est_p], [idx_p], s=46, color="#009E73", zorder=3)
        p_labels = [f"{humanize_meta_token(p['rhs'])[:11]} -> {humanize_meta_token(p['lhs'])[:11]}" for p in paths]
        ax2.set_yticks(y_idx)
        ax2.set_yticklabels(p_labels, fontsize=8.1)
        ax2.set_xlabel("Stage 2 WLS Path Estimate [95% CI]", fontsize=8.8)
        ax2.set_title("B. Stage 2 WLS Structural Paths", fontsize=9.2, fontweight="bold", pad=10)
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    # Engine 3 (`nma`): Panel A Circular Network Evidence Graph + Panel B P-Score Ranking Bar Chart
    edges = [e for e in (results.get("network_edges") or []) if isinstance(e, Mapping)]
    contrasts = [c for c in (results.get("contrasts_vs_reference") or []) if isinstance(c, Mapping)]
    trts = [str(c["treatment"]) for c in contrasts]
    n_t = max(len(trts), 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.7), gridspec_kw={"wspace": 0.38})
    ax1.set_xlim(-1.35, 1.35)
    ax1.set_ylim(-1.30, 1.30)
    ax1.axis("off")
    angles = np.linspace(0.5 * math.pi, 2.5 * math.pi, n_t, endpoint=False)
    coords = {tr: (0.82 * math.cos(a), 0.82 * math.sin(a)) for tr, a in zip(trts, angles, strict=False)}

    for e in edges:
        t1, t2 = str(e["treat1"]), str(e["treat2"])
        k_cnt = int(e.get("k_trials_count") or 1)
        if t1 in coords and t2 in coords:
            x1, y1 = coords[t1]
            x2, y2 = coords[t2]
            ax1.plot([x1, x2], [y1, y2], color="#64748B", linewidth=1.0 + 0.45 * min(k_cnt, 10), zorder=1)

    for tr, (cx, cy) in coords.items():
        ax1.scatter([cx], [cy], s=260, color="#0072B2", edgecolor="#FFFFFF", linewidth=1.5, zorder=3)
        lbl_y = cy + (0.24 if cy >= 0 else -0.24)
        ax1.text(cx, lbl_y, humanize_meta_token(tr), ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Network Evidence Geometry", fontsize=9.2, fontweight="bold")

    sorted_c = sorted(contrasts, key=lambda c: float(c.get("p_score") or 0.0))
    y_pos = np.arange(len(sorted_c))
    ps = [float(c.get("p_score") or 0.0) for c in sorted_c]
    ax2.barh(y_pos, ps, height=0.52, color="#009E73", alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([humanize_meta_token(c["treatment"]) for c in sorted_c], fontsize=8.3)
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("Frequentist Ranking P-Score", fontsize=8.8)
    ax2.set_title("B. Treatment Hierarchy (P-Scores)", fontsize=9.2, fontweight="bold")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def render_sensitivity_figure4_pdf(results: Mapping[str, Any], out_pdf: Path) -> None:
    """Render 2-panel Publication-Bias / Model Sensitivity & Study-Level Stability PDF."""
    _apply_clean_rc()
    mode = str(results.get("synthesis_mode") or "pairwise_che")

    if mode == "pairwise_che":
        prim = results.get("primary_pooled") or {}
        pb = results.get("publication_bias") or {}
        rho_sw = [r for r in (results.get("rho_sensitivity") or []) if isinstance(r, Mapping)]
        loo = [s for s in ((results.get("leave_one_out") or {}).get("studies") or []) if isinstance(s, Mapping)]

        specs: list[tuple[str, float, float, float]] = [
            ("Primary RE/CHE", float(prim["estimate"]), float(prim["ci_lower"]), float(prim["ci_upper"])),
        ]
        s3 = pb.get("vevea_hedges_3psm") or {}
        if s3.get("estimate") is not None:
            specs.append(("Vevea-Hedges 3PSM", float(s3["estimate"]), float(s3["ci_lower"]), float(s3["ci_upper"])))
        pp = pb.get("pet_peese") or {}
        if pp.get("estimate") is not None:
            specs.append((f"PET-PEESE ({pp.get('selected_tier', 'PET')})", float(pp["estimate"]), float(pp["ci_lower"]), float(pp["ci_upper"])))
        mv = pb.get("mathur_vanderweele") or {}
        if mv.get("nonaffirmative_estimate") is not None and mv.get("nonaffirmative_ci_lower") is not None:
            specs.append(("Non-Affirmative Only", float(mv["nonaffirmative_estimate"]), float(mv["nonaffirmative_ci_lower"]), float(mv["nonaffirmative_ci_upper"])))
        for r_obj in rho_sw:
            specs.append((f"CHE (rho = {float(r_obj['rho']):.1f})", float(r_obj["estimate"]), float(r_obj["ci_lower"]), float(r_obj["ci_upper"])))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.1), gridspec_kw={"wspace": 0.42})
        ax1.axvline(0.0, color="#888888", linestyle="--", linewidth=0.9)
        y_a = np.arange(len(specs))[::-1]
        for yp_i, (_, est_s, lo_s, hi_s) in zip(y_a, specs, strict=False):
            ax1.plot([lo_s, hi_s], [yp_i, yp_i], color="#1F4E79", linewidth=1.5)
            ax1.scatter([est_s], [yp_i], s=40, color="#0072B2", zorder=3)
        ax1.set_yticks(y_a)
        ax1.set_yticklabels([s[0] for s in specs], fontsize=8.1)
        ax1.set_xlabel("Pooled Estimate [95% CI]", fontsize=8.8)
        ax1.set_title("A. Bias & Covariance Triangulation", fontsize=9.1, fontweight="bold")

        # Panel B: Leave-One-Study-Out stability (subsample y-tick labels cleanly when K > 22)
        loo_sorted = sorted(loo, key=lambda x: float(x["estimate"]))
        y_b = np.arange(len(loo_sorted))
        mu_p = float(prim["estimate"])
        ax2.axvline(mu_p, color="#D55E00", linestyle="--", linewidth=1.1)
        for idx_l, l_obj in enumerate(loo_sorted):
            ax2.plot([float(l_obj["ci_lower"]), float(l_obj["ci_upper"])], [idx_l, idx_l], color="#64748B", linewidth=1.1)
            ax2.scatter([float(l_obj["estimate"])], [idx_l], s=28, color="#009E73", zorder=3)

        step_lbl = max(1, math.ceil(len(loo_sorted) / 18))
        tick_idxs = list(range(0, len(loo_sorted), step_lbl))
        ax2.set_yticks(tick_idxs)
        ax2.set_yticklabels([f"Omit {humanize_meta_token(loo_sorted[i]['omitted_study'])[:14]}" for i in tick_idxs], fontsize=7.9)
        ax2.set_xlabel("Leave-One-Study-Out Estimate [95% CI]", fontsize=8.8)
        ax2.set_title("B. Leave-One-Study-Out Stability", fontsize=9.1, fontweight="bold")
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    # Engine 2 (MASEM) & Engine 3 (NMA) sensitivity comparison figure
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.axvline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    if mode == "masem":
        paths = [p for p in ((results.get("stage2_wls_fit") or {}).get("paths") or []) if isinstance(p, Mapping)]
        y_idx = np.arange(len(paths))
        for idx_p, p_obj in enumerate(paths):
            ax.plot([float(p_obj["mc_ci_lower"]), float(p_obj["mc_ci_upper"])], [idx_p, idx_p], color="#D55E00", linewidth=1.5)
            ax.scatter([float(p_obj["estimate"])], [idx_p], s=42, color="#0072B2", zorder=3)
        ax.set_yticks(y_idx)
        ax.set_yticklabels([humanize_meta_token(p.get("label") or p.get("lhs"))[:24] for p in paths], fontsize=8.2)
        ax.set_xlabel("Parameter Estimate & Monte Carlo 95% CI", fontsize=8.8)
        ax.set_title("Direct & Mediated Structural Sensitivity Intervals", fontsize=9.2, fontweight="bold")
    else:
        nsplit = [r for r in (results.get("nodesplit") or []) if isinstance(r, Mapping)]
        y_idx = np.arange(len(nsplit))
        for i, r in enumerate(nsplit):
            d_est, d_se = float(r["direct_estimate"]), float(r["direct_se"])
            ind_est, ind_se = float(r["indirect_estimate"]), float(r["indirect_se"])
            ax.plot([d_est - 1.96 * d_se, d_est + 1.96 * d_se], [i + 0.14, i + 0.14], color="#0072B2", linewidth=1.4, label="Direct" if i == 0 else "")
            ax.scatter([d_est], [i + 0.14], s=32, color="#0072B2")
            ax.plot([ind_est - 1.96 * ind_se, ind_est + 1.96 * ind_se], [i - 0.14, i - 0.14], color="#D55E00", linewidth=1.4, label="Indirect" if i == 0 else "")
            ax.scatter([ind_est], [i - 0.14], s=32, color="#D55E00")
        ax.set_yticks(y_idx)
        ax.set_yticklabels([humanize_meta_token(r["comparison"])[:22] for r in nsplit], fontsize=8.1)
        ax.set_xlabel("Direct vs. Indirect Treatment Contrast [95% CI]", fontsize=8.8)
        ax.set_title("Node-Splitting Direct vs. Indirect Evidence Consistency", fontsize=9.2, fontweight="bold")
        if nsplit:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=8.3)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def compile_meta_displays(run_dir: str | Path) -> dict[str, Any]:
    """Compile all 4 `\\val{}`-locked `booktabs` tables + 4 vector PDFs (+ appendix continuations)."""
    rdir = Path(run_dir)
    results = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
    prisma = json.loads((rdir / "prisma_flow.json").read_text(encoding="utf-8"))

    tables_dir = rdir / "tables"
    figures_dir = rdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    mode = str(results.get("synthesis_mode") or "pairwise_che")
    if mode == "masem":
        table_specs = _build_tables_masem(results, tables_dir)
    elif mode == "nma":
        table_specs = _build_tables_nma(results, tables_dir)
    else:
        table_specs = _build_tables_pairwise_che(results, tables_dir)

    render_prisma_2020_flow_pdf(
        prisma,
        figures_dir / "meta_fig1_prisma.pdf",
        input_regime=str(results.get("input_regime") or ""),
        results=results,
    )
    appendix_figs = render_forest_with_pagination(rdir, results, figures_dir)
    render_mode_figure3_pdf(rdir, results, figures_dir / "meta_fig3_funnel_contours.pdf")
    render_sensitivity_figure4_pdf(results, figures_dir / "meta_fig4_sensitivity.pdf")

    main_figs = [
        "figures/meta_fig1_prisma.pdf",
        "figures/meta_fig2_forest.pdf",
        "figures/meta_fig3_funnel_contours.pdf",
        "figures/meta_fig4_sensitivity.pdf",
    ]
    manifest = {
        "schema_version": "v12-meta-display-schemas/1",
        "synthesis_mode": mode,
        "tables": table_specs,
        "figures": [
            {"display_id": f"meta_fig{i}", "figure_number": f"Figure {i}", "path": fp}
            for i, fp in enumerate(main_figs, start=1)
        ],
        "figure_paths": main_figs,
        "appendix_figures": appendix_figs,
    }
    manifest["figures_rel"] = main_figs
    # Also provide flat `"figures": main_figs` list under `"main_figures"` and keep dict list for `claim_ledger`
    (rdir / "display_schemas.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "tables": [t["path"] for t in table_specs],
        "figures": main_figs,
        "appendix_figures": appendix_figs,
        "manifest": manifest,
    }
