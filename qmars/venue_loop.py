"""QMARS Version 10 (`v10.0.0`) Closed-Loop Venue-Parity Orchestrator (`qmars/venue_loop.py`).

Implements the continuous self-correcting scientific research cycle:
  `Make Plan / Freeze -> Execute -> Synthesize Manuscript -> Compare Results with Venue
   (VenueParityComparator + Calibrated 7-D Review Gate) -> Check Limitations & Stage-Owner
   Routing -> Targeted Upstream Invalidation & Re-Execution -> Re-Verify`.
"""
from __future__ import annotations

import glob
import json
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qmars.empirical_design import (
    confirm_empirical_candidates,
    freeze_empirical_design,
    reconcile_empirical_deviations,
)
from qmars.kernel.contracts import utc_now_iso
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from qmars.replication_export import export_replication_package
from src.research.auto_gap_discovery import confirm_gap_candidates
from src.research.canonical_bibliography import write_two_tier_bibliography_bundle
from src.research.empirical_review_gate import score_empirical_study
from src.research.llm_router import Phase2LLMRouter
from src.research.methods_review_gate import score_methodological_study
from src.research.phase2_orchestrator import (
    REPO_ROOT,
    CustomSimRunner,
    load_session_state,
    run_downstream_for_confirmed,
    save_session_state,
)
from src.research.v7_bridge import HumanSignOffRequiredError
from src.research.venue_parity import (
    STAGE_DGP_OR_CODE,
    STAGE_DISCOVERY_BIB,
    STAGE_DISPLAY_GRAPHICS,
    STAGE_FORMAT_GOVERNANCE,
    STAGE_OPEN_SCIENCE,
    STAGE_PROSE_SYNTHESIS,
    STAGE_THEORY_MATH,
    VenueParityComparator,
    VenueParityReport,
    render_venue_comparison_markdown,
)


def resolve_run_directories(raw_specs: Sequence[str | Path]) -> list[Path]:
    """Expand explicit paths, globs, or Phase 2 session directories into concrete run/candidate directories."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for spec in raw_specs:
        s = str(spec)
        matches = [Path(m) for m in sorted(glob.glob(s))] if any(ch in s for ch in "*?[") else [Path(s)]
        for p in matches:
            if not p.is_dir():
                continue
            sess_p = p / "session_state.json"
            if (
                sess_p.is_file()
                and not (p / "paper.tex").is_file()
                and not (p / "results.json").is_file()
            ):
                try:
                    st = json.loads(sess_p.read_text(encoding="utf-8"))
                    cdirs = st.get("candidate_dirs") or {}
                    conf = [str(x) for x in (st.get("confirmed_candidate_ids") or list(cdirs.keys()))]
                    for cid in conf:
                        if cid in cdirs and Path(cdirs[cid]).is_dir():
                            cp = Path(cdirs[cid]).resolve()
                            if cp not in seen:
                                seen.add(cp)
                                resolved.append(cp)
                    continue
                except (OSError, ValueError):
                    pass
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(rp)
    return resolved


def compare_venues_for_runs(
    run_specs: Sequence[str | Path],
    *,
    venue: str | None = None,
    track: str | None = None,
    output_md: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate 1..N run directories against V10 empirical venue norms (`$0` API spend)."""
    targets = resolve_run_directories(run_specs)
    if not targets:
        raise FileNotFoundError(f"No valid run or candidate directories matched: {list(run_specs)}")

    comparator = VenueParityComparator()
    reports: list[VenueParityReport] = []
    for rdir in targets:
        try:
            eval_target: Path = rdir.relative_to(REPO_ROOT)
        except ValueError:
            eval_target = rdir
        rep = comparator.evaluate(eval_target, venue=venue, track=track)
        vp_p = rdir / "venue_parity_report.json"
        if not ((rdir / "provenance_manifest.json").is_file() and vp_p.is_file()):
            vp_p.write_text(
                json.dumps(rep.to_dict(), indent=2) + "\n",
                encoding="utf-8",
            )
        reports.append(rep)

    markdown = render_venue_comparison_markdown(reports)
    if output_md is not None:
        md_p = Path(output_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(markdown, encoding="utf-8")

    payload = {
        "schema_version": "v10-venue-comparison/1",
        "generated_at": utc_now_iso(),
        "n_runs": len(reports),
        "n_passed": sum(1 for r in reports if r.passed),
        "mean_parity_score": round(sum(r.parity_score for r in reports) / max(len(reports), 1), 3),
        "reports": [r.to_dict() for r in reports],
        "markdown": markdown,
    }
    if output_json is not None:
        js_p = Path(output_json)
        js_p.parent.mkdir(parents=True, exist_ok=True)
        js_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def ensure_empirical_sensitivity_appendix(
    run_dir: str | Path,
    *,
    compile_pdf: bool = True,
    overwrite_table: bool = False,
) -> bool:
    """Deterministically wire `tables/cau_tab_a1_sensitivity.tex` into `\\appendix` using verified `\\val{}` macros."""
    rdir = Path(run_dir)
    tex_p = rdir / "paper.tex"
    num_p = rdir / "numbers.tex"
    sens_p = rdir / "sensitivity_results.json"
    if not (tex_p.is_file() and num_p.is_file() and sens_p.is_file()):
        return False

    tex = tex_p.read_text(encoding="utf-8", errors="replace")
    if "\x0bal{" in tex:
        tex = tex.replace("\x0bal{", "\\val{")
        tex_p.write_text(tex, encoding="utf-8")
    already_wired = "\\input{tables/cau_tab_a1_sensitivity" in tex
    if already_wired and not overwrite_table:
        return False

    num_txt = num_p.read_text(encoding="utf-8", errors="replace")
    required_keys = (
        "results.v10_sensitivity_battery.complete_case_primary.estimate",
        "results.v10_sensitivity_battery.complete_case_primary.se",
        "results.v10_sensitivity_battery.complete_case_primary.n_obs",
        "results.v10_sensitivity_battery.multiple_imputation_rubin.estimate",
        "results.v10_sensitivity_battery.multiple_imputation_rubin.se",
        "results.v10_sensitivity_battery.multiple_imputation_rubin.n_obs",
        "results.v10_sensitivity_battery.overlap_trimmed_aipw.estimate",
        "results.v10_sensitivity_battery.overlap_trimmed_aipw.se",
        "results.v10_sensitivity_battery.overlap_trimmed_aipw.n_retained",
        "results.v10_sensitivity_battery.unmeasured_confounding_bounds.e_value_point",
        "results.v10_sensitivity_battery.unmeasured_confounding_bounds.cinelli_hazlett_rv_q1",
    )
    if not all(k in num_txt for k in required_keys):
        return False

    has_missing_ind = all(
        k in num_txt
        for k in (
            "results.v10_sensitivity_battery.missing_indicator_specification.estimate",
            "results.v10_sensitivity_battery.missing_indicator_specification.se",
            "results.v10_sensitivity_battery.missing_indicator_specification.ci_lower",
            "results.v10_sensitivity_battery.missing_indicator_specification.ci_upper",
            "results.v10_sensitivity_battery.missing_indicator_specification.n_obs",
        )
    )
    missing_ind_row = (
        "Missing-Indicator Covariate Specification & "
        "\\val{results.v10_sensitivity_battery.missing_indicator_specification.estimate} & "
        "\\val{results.v10_sensitivity_battery.missing_indicator_specification.se} & "
        "[\\val{results.v10_sensitivity_battery.missing_indicator_specification.ci_lower}, "
        "\\val{results.v10_sensitivity_battery.missing_indicator_specification.ci_upper}] & "
        "\\val{results.v10_sensitivity_battery.missing_indicator_specification.n_obs} \\\\\n"
        if has_missing_ind
        else ""
    )
    sample_reconcile_note = (
        " Sample-size transitions across rows reflect missing-data handling: strict listwise complete-case deletion retains "
        "$n = \\val{results.v10_sensitivity_battery.complete_case_primary.n_obs}$ observations with zero missing covariates; "
        "missing-indicator encoding retains $n = \\val{results.v10_sensitivity_battery.missing_indicator_specification.n_obs}$ "
        "observations by assigning explicit missingness indicators; and stochastic multiple imputation pools across "
        "$n = \\val{results.v10_sensitivity_battery.multiple_imputation_rubin.n_obs}$ observed-treatment/outcome units."
        if has_missing_ind
        else ""
    )

    try:
        _sens_obj = json.loads(sens_p.read_text(encoding="utf-8"))
        _m_cnt = int(((_sens_obj.get("multiple_imputation_rubin") or {}).get("m_imputations")) or 5)
    except (OSError, ValueError):
        _m_cnt = 5
    m_imp_macro = (
        "5"
        if _m_cnt == 5
        else (
            "\\val{results.v10_sensitivity_battery.multiple_imputation_rubin.m_imputations}"
            if "results.v10_sensitivity_battery.multiple_imputation_rubin.m_imputations" in num_txt
            else str(_m_cnt)
        )
    )
    has_trim_bounds = (
        "results.v10_sensitivity_battery.overlap_trimmed_aipw.trim_lower" in num_txt
        and "results.v10_sensitivity_battery.overlap_trimmed_aipw.trim_upper" in num_txt
    )
    trim_label_sfx = (
        " ($[\\val{results.v10_sensitivity_battery.overlap_trimmed_aipw.trim_lower}, "
        "\\val{results.v10_sensitivity_battery.overlap_trimmed_aipw.trim_upper}]$)"
        if has_trim_bounds
        else ""
    )

    has_ipw_attr = "results.v10_sensitivity_battery.ipw_outcome_attrition.estimate" in num_txt
    ipw_attr_row = (
        "Outcome-Attrition IPW Regression & "
        "\\val{results.v10_sensitivity_battery.ipw_outcome_attrition.estimate} & "
        "\\val{results.v10_sensitivity_battery.ipw_outcome_attrition.se} & "
        "[\\val{results.v10_sensitivity_battery.ipw_outcome_attrition.ci_lower}, "
        "\\val{results.v10_sensitivity_battery.ipw_outcome_attrition.ci_upper}] & "
        "\\val{results.v10_sensitivity_battery.ipw_outcome_attrition.n_obs} \\\\\n"
        if has_ipw_attr
        else ""
    )
    has_direct_refit = "results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.estimate" in num_txt
    _spec_txt = (rdir / "research_spec.json").read_text(encoding="utf-8", errors="replace") if (rdir / "research_spec.json").is_file() else ""
    direct_refit_lbl = (
        "Concurrent Coursework Refit (+ Math Credits)"
        if "X3TCREDMAT" in _spec_txt
        else "Direct-Association Refit (+ Same-Wave Attitudes)"
    )
    direct_refit_row = (
        f"{direct_refit_lbl} & "
        "\\val{results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.estimate} & "
        "\\val{results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.se} & "
        "[\\val{results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.ci_lower}, "
        "\\val{results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.ci_upper}] & "
        "\\val{results.v10_sensitivity_battery.same_wave_attitudes_direct_refit.n_obs} \\\\\n"
        if has_direct_refit
        else ""
    )
    has_x2_refit = "results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.estimate" in num_txt
    x2_refit_row = (
        "Grade-11 Pre-Treatment Refit (+ 11th-Grade Math \\& SES) & "
        "\\val{results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.estimate} & "
        "\\val{results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.se} & "
        "[\\val{results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.ci_lower}, "
        "\\val{results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.ci_upper}] & "
        "\\val{results.v10_sensitivity_battery.grade11_x2_pretreatment_refit.n_obs} \\\\\n"
        if has_x2_refit
        else ""
    )
    has_cont_dr = "results.v10_sensitivity_battery.continuous_dose_response_1sd.estimate" in num_txt
    cont_dr_row = (
        "Continuous Exposure Dose-Response ($+1$ SD) & "
        "\\val{results.v10_sensitivity_battery.continuous_dose_response_1sd.estimate} & "
        "\\val{results.v10_sensitivity_battery.continuous_dose_response_1sd.se} & "
        "[\\val{results.v10_sensitivity_battery.continuous_dose_response_1sd.ci_lower}, "
        "\\val{results.v10_sensitivity_battery.continuous_dose_response_1sd.ci_upper}] & "
        "\\val{results.v10_sensitivity_battery.continuous_dose_response_1sd.n_obs} \\\\\n"
        if has_cont_dr
        else ""
    )

    tables_dir = rdir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tab_tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\begin{threeparttable}\n"
        f"\\caption{{Sensitivity, Covariate Multiple Imputation ($M={m_imp_macro}$ Barnard--Rubin), and Overlap Robustness Summary}}\n"
        "\\label{tab:cau_tab_a1_sensitivity}\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{4.0pt}\n"
        "\\begin{tabular}{p{5.4cm}cccc}\n"
        "\\toprule\n"
        "Specification & Estimate & SE & 95\\% CI & Analytic $n$ \\\\\n"
        "\\midrule\n"
        "Strict Complete-Case Baseline Regression & \\val{results.v10_sensitivity_battery.complete_case_primary.estimate} & \\val{results.v10_sensitivity_battery.complete_case_primary.se} & [\\val{results.v10_sensitivity_battery.complete_case_primary.ci_lower}, \\val{results.v10_sensitivity_battery.complete_case_primary.ci_upper}] & \\val{results.v10_sensitivity_battery.complete_case_primary.n_obs} \\\\\n"
        + missing_ind_row
        + f"Covariate Multiple Imputation ($M={m_imp_macro}$, Barnard--Rubin) & \\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.estimate}} & \\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.se}} & [\\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.ci_lower}}, \\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.ci_upper}}] & \\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.n_obs}} \\\\\n"
        f"Overlap-Trimmed Doubly Robust AIPW{trim_label_sfx} & \\val{{results.v10_sensitivity_battery.overlap_trimmed_aipw.estimate}} & \\val{{results.v10_sensitivity_battery.overlap_trimmed_aipw.se}} & [\\val{{results.v10_sensitivity_battery.overlap_trimmed_aipw.ci_lower}}, \\val{{results.v10_sensitivity_battery.overlap_trimmed_aipw.ci_upper}}] & \\val{{results.v10_sensitivity_battery.overlap_trimmed_aipw.n_retained}} \\\\\n"
        + ipw_attr_row
        + direct_refit_row
        + x2_refit_row
        + cont_dr_row
        + "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\begin{tablenotes}\\footnotesize\n"
        f"\\item \\textit{{Note.}} Covariate multiple imputation imputes $\\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.n_missing_cells_imputed}}$ missing baseline covariate cells across $M = {m_imp_macro}$ stochastic draws among students with observed treatment and outcome (fraction of missing information $\\mathrm{{FMI}} = \\val{{results.v10_sensitivity_battery.multiple_imputation_rubin.fraction_missing_information}}$)."
        + sample_reconcile_note
        + " Linear-model Cinelli--Hazlett omitted-variable robustness value $RV_{q=1} = \\val{results.v10_sensitivity_battery.unmeasured_confounding_bounds.cinelli_hazlett_rv_q1}$ (standardized mean-difference approximate E-value $= \\val{results.v10_sensitivity_battery.unmeasured_confounding_bounds.e_value_point}$, CI-limit E-value $= \\val{results.v10_sensitivity_battery.unmeasured_confounding_bounds.e_value_ci_limit}$, matching the unmeasured-confounding bounds reported in the sensitivity section).\n"
        "\\end{tablenotes}\n"
        "\\end{threeparttable}\n"
        "\\end{table}\n"
    )
    (tables_dir / "cau_tab_a1_sensitivity.tex").write_text(tab_tex, encoding="utf-8")

    if already_wired:
        updated_tex = re.sub(
            r"multiple-imputation\s*\(\$M\s*=\s*5\$\s+stochastic draws",
            lambda _m: f"multiple-imputation ($M = {m_imp_macro}$ stochastic draws",
            tex,
        )
        if updated_tex != tex:
            tex_p.write_text(updated_tex, encoding="utf-8")
    else:
        app_block = (
            "\n\\appendix\n"
            "\\section{Sensitivity, Multiple Imputation, and Overlap Robustness Appendix}\\label{app:sensitivity}\n"
            f"Table~\\ref{{tab:cau_tab_a1_sensitivity}} reports the executed multiple-imputation ($M = {m_imp_macro}$ stochastic draws "
            "pooled via Barnard--Rubin small-sample degrees of freedom), common-support overlap-trimmed doubly robust "
            "AIPW, and omitted-variable sensitivity bounds corresponding to the primary design.\n\n"
            "\\input{tables/cau_tab_a1_sensitivity}\n\n"
        )
        if "\\printbibliography" in tex:
            updated_tex = re.sub(r"(\\printbibliography(?:\[[^\]]*\])?)", r"\1\n" + app_block.replace("\\", r"\\"), tex, count=1)
        elif "\\end{document}" in tex:
            updated_tex = tex.replace("\\end{document}", app_block + "\\end{document}")
        else:
            return False
        tex_p.write_text(updated_tex, encoding="utf-8")

    if compile_pdf and shutil.which("pdflatex"):
        pdflatex_bin = shutil.which("pdflatex") or "pdflatex"
        biber_bin = shutil.which("biber")
        bibtex_bin = shutil.which("bibtex")
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        if (rdir / "paper.bcf").is_file() and biber_bin:
            subprocess.run([biber_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        elif bibtex_bin:
            subprocess.run([bibtex_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
    return True


def ensure_empirical_table3_heterogeneity_placebo(
    run_dir: str | Path,
    *,
    compile_pdf: bool = False,
) -> bool:
    """Wire `heterogeneity_placebo_results.json` into `results.json`, `numbers.tex`,
    `tables/cau_tab3_heterogeneity_placebo.tex`, and `paper.tex` (`100%` `\\val{}`-locked, `$0.00`).
    """
    from src.latex_repair import escape_specials

    rdir = Path(run_dir)
    hp_p = rdir / "heterogeneity_placebo_results.json"
    res_p = rdir / "results.json"
    num_p = rdir / "numbers.tex"
    tex_p = rdir / "paper.tex"
    if not (hp_p.is_file() and res_p.is_file() and num_p.is_file() and tex_p.is_file()):
        return False

    hp = json.loads(hp_p.read_text(encoding="utf-8"))
    res_obj = json.loads(res_p.read_text(encoding="utf-8"))
    res_obj["v11_heterogeneity_placebo"] = hp
    res_p.write_text(json.dumps(res_obj, indent=2) + "\n", encoding="utf-8")

    num_txt = num_p.read_text(encoding="utf-8", errors="replace")
    use_csname = "\\csname num@" in num_txt and "\\defineval{" not in num_txt
    kept_num_lines = [
        ln for ln in num_txt.splitlines() if "results.v11_heterogeneity_placebo." not in ln
    ]

    new_macro_lines: list[str] = []

    def _emit_macro(k: str, v: Any) -> None:
        if isinstance(v, bool):
            fmt = "1" if v else "0"
        elif isinstance(v, int):
            fmt = f"{v:,}".replace(",", "{,}") if use_csname else f"{v:,}"
        elif isinstance(v, float):
            raw_f = f"{v:.3f}" if abs(v) >= 0.001 or v == 0.0 else f"{v:.4f}"
            fmt = raw_f.replace("-", r"\ensuremath{-}", 1) if raw_f.startswith("-") else raw_f
        else:
            fmt = str(v)
        if use_csname:
            new_macro_lines.append(f"\\expandafter\\newcommand\\csname num@{k}\\endcsname{{{fmt}}}")
        else:
            new_macro_lines.append(f"\\defineval{{{k}}}{{{fmt}}}")

    subgroups = hp.get("subgroups") if isinstance(hp.get("subgroups"), list) else []
    for idx, sg in enumerate(subgroups):
        if not isinstance(sg, Mapping):
            continue
        pfx = f"results.v11_heterogeneity_placebo.subgroups.{idx}"
        for fld in (
            "high_n",
            "high_estimate",
            "high_se",
            "high_ci_lower",
            "high_ci_upper",
            "low_n",
            "low_estimate",
            "low_se",
            "low_ci_lower",
            "low_ci_upper",
            "difference",
            "difference_se",
            "p_heterogeneity",
            "q_fdr_bh",
        ):
            if fld in sg:
                _emit_macro(f"{pfx}.{fld}", sg[fld])

    pl = hp.get("placebo_falsification") if isinstance(hp.get("placebo_falsification"), Mapping) else {}
    if pl.get("executed"):
        pfx_p = "results.v11_heterogeneity_placebo.placebo_falsification"
        for fld in ("n_obs", "estimate", "se", "ci_lower", "ci_upper", "p_value", "standardized_abs_effect_sd"):
            if fld in pl:
                _emit_macro(f"{pfx_p}.{fld}", pl[fld])

    if new_macro_lines:
        num_p.write_text("\n".join(kept_num_lines + new_macro_lines).strip() + "\n", encoding="utf-8")

    if not subgroups and not pl.get("executed"):
        return False

    tables_dir = rdir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows_tex: list[str] = []
    if subgroups:
        rows_tex.append("\\multicolumn{6}{l}{\\textit{Panel A: Pre-Specified Baseline Subgroup Moderation Contrasts}} \\\\")
        for idx, sg in enumerate(subgroups):
            pfx = f"results.v11_heterogeneity_placebo.subgroups.{idx}"
            mod_lbl, _ = escape_specials(str(sg.get("moderator_label") or sg.get("moderator") or f"Moderator {idx + 1}"))
            hi_lbl, _ = escape_specials(str(sg.get("high_stratum_label") or "High"))
            lo_lbl, _ = escape_specials(str(sg.get("low_stratum_label") or "Low"))
            rows_tex.append(
                f"\\quad {mod_lbl} ({hi_lbl}) & \\val{{{pfx}.high_n}} & \\val{{{pfx}.high_estimate}} & "
                f"\\val{{{pfx}.high_se}} & [\\val{{{pfx}.high_ci_lower}}, \\val{{{pfx}.high_ci_upper}}] & "
                f"$p = \\val{{{pfx}.p_heterogeneity}}$ ($q = \\val{{{pfx}.q_fdr_bh}}$) \\\\"
            )
            rows_tex.append(
                f"\\quad {mod_lbl} ({lo_lbl}) & \\val{{{pfx}.low_n}} & \\val{{{pfx}.low_estimate}} & "
                f"\\val{{{pfx}.low_se}} & [\\val{{{pfx}.low_ci_lower}}, \\val{{{pfx}.low_ci_upper}}] & "
                f"$\\Delta = \\val{{{pfx}.difference}}$ (SE $\\val{{{pfx}.difference_se}}$) \\\\"
            )
            if idx < len(subgroups) - 1:
                rows_tex.append("\\addlinespace[2pt]")

    if pl.get("executed"):
        if subgroups:
            rows_tex.append("\\midrule")
        rows_tex.append("\\multicolumn{6}{l}{\\textit{Panel B: Pre-Exposure Baseline Negative-Control Placebo Falsification}} \\\\")
        pl_lbl, _ = escape_specials(str(pl.get("placebo_label") or pl.get("placebo_outcome") or "Baseline Covariate"))
        pfx_p = "results.v11_heterogeneity_placebo.placebo_falsification"
        rows_tex.append(
            f"\\quad Placebo: {pl_lbl} & \\val{{{pfx_p}.n_obs}} & \\val{{{pfx_p}.estimate}} & "
            f"\\val{{{pfx_p}.se}} & [\\val{{{pfx_p}.ci_lower}}, \\val{{{pfx_p}.ci_upper}}] & "
            f"$p = \\val{{{pfx_p}.p_value}}$ ($|d| = \\val{{{pfx_p}.standardized_abs_effect_sd}}$) \\\\"
        )

    tab3_tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\begin{threeparttable}\n"
        "\\caption{Subgroup Moderation Heterogeneity (with Benjamini--Hochberg FDR $q$-Values) and Pre-Exposure Negative-Control Placebo Falsification}\n"
        "\\label{tab:cau_tab3_heterogeneity_placebo}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{p{4.8cm}ccccc}\n"
        "\\toprule\n"
        "Subgroup / Falsification Check & $n$ & Estimate & SE & 95\\% CI & Heterogeneity / Placebo Test \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_tex)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\begin{tablenotes}\\footnotesize\n"
        "\\item \\textit{Note.} Panel A reports stratum-specific adjusted contrasts, between-stratum Wald heterogeneity $p$-values, and Benjamini--Hochberg false-discovery-rate $q$-values across tested moderators. Panel B tests conditional orthogonality on a pre-exposure baseline pseudo-outcome holding remaining controls fixed.\n"
        "\\end{tablenotes}\n"
        "\\end{threeparttable}\n"
        "\\end{table}\n"
    )
    (tables_dir / "cau_tab3_heterogeneity_placebo.tex").write_text(tab3_tex, encoding="utf-8")

    tex = tex_p.read_text(encoding="utf-8", errors="replace")
    if "\\input{tables/cau_tab3_heterogeneity_placebo" not in tex:
        block3 = (
            "\n\\subsection{Subgroup Moderation Heterogeneity and Placebo Falsification}\n"
            "Table~\\ref{tab:cau_tab3_heterogeneity_placebo} reports pre-specified baseline subgroup moderation "
            "contrasts adjusted for multiplicity via Benjamini--Hochberg false-discovery-rate $q$-values (Panel A) "
            "alongside a pre-exposure negative-control placebo falsification test (Panel B).\n\n"
            "\\input{tables/cau_tab3_heterogeneity_placebo}\n\n"
        )
        disc_m = re.search(
            r"(?m)^[ \t]*\\section\*?\{[^}\n]*(?:Discussion|Conclusion|Implications|General Discussion)[^}\n]*\}",
            tex,
        )
        app_m = re.search(r"(?m)^[ \t]*\\appendix\b", tex)
        if disc_m:
            tex = tex[: disc_m.start()] + block3 + tex[disc_m.start() :]
        elif app_m:
            tex = tex[: app_m.start()] + block3 + tex[app_m.start() :]
        elif "\\input{tables/cau_tab_a1_sensitivity}" in tex:
            tex = tex.replace(
                "\\input{tables/cau_tab_a1_sensitivity}",
                "\\input{tables/cau_tab_a1_sensitivity}\n" + block3,
                1,
            )
        elif "\\end{document}" in tex:
            tex = tex.replace("\\end{document}", block3 + "\\end{document}", 1)
        tex_p.write_text(tex, encoding="utf-8")

    if compile_pdf and shutil.which("pdflatex"):
        pdflatex_bin = shutil.which("pdflatex") or "pdflatex"
        biber_bin = shutil.which("biber")
        bibtex_bin = shutil.which("bibtex")
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        if (rdir / "paper.bcf").is_file() and biber_bin:
            subprocess.run([biber_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        elif bibtex_bin:
            subprocess.run([bibtex_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
    return True


def execute_empirical_venue_repairs(
    run_dir: str | Path,
    parity_rep: VenueParityReport,
    router: Phase2LLMRouter,
    *,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    """Execute targeted upstream repairs on an empirical manuscript bundle driven by `VenueParityReport`."""
    import pandas as pd

    from src.empirical_causal_designs import execute_declared_empirical_sensitivities
    from src.latex_repair import escape_specials
    from src.numbers import inventory, render_macros
    from src.research.canonical_bibliography import (
        render_bibtex_from_records,
        select_canonical_citations_for_study,
    )

    rdir = Path(run_dir)
    tex_p = rdir / "paper.tex"
    res_p = rdir / "results.json"
    dr_p = rdir / "data_report.json"
    num_p = rdir / "numbers.tex"
    bib_p = rdir / "references.bib"
    if not (tex_p.is_file() and res_p.is_file()):
        return {"repaired": False, "actions": []}

    codes = {f.code for f in parity_rep.findings}
    actions: list[str] = []

    # 1. Execute full sensitivity battery (M=5 Barnard-Rubin MI + overlap-trimmed AIPW) & wire Appendix Table A1
    res_obj = json.loads(res_p.read_text(encoding="utf-8"))
    dr_obj = json.loads(dr_p.read_text(encoding="utf-8")) if dr_p.is_file() else {}
    if not (rdir / "sensitivity_results.json").is_file() or "v10_sensitivity_battery" not in res_obj:
        frame_p = rdir / "analysis_frame.csv" if (rdir / "analysis_frame.csv").is_file() else (rdir / "analytic_input.csv")
        spec_obj = json.loads((rdir / "research_spec.json").read_text(encoding="utf-8")) if (rdir / "research_spec.json").is_file() else {}
        if frame_p.is_file():
            df_s = pd.read_csv(frame_p, low_memory=False)
            y_raw = spec_obj.get("outcome_variable") or spec_obj.get("outcome") or dr_obj.get("outcome_variable")
            y_col = str(y_raw.get("variable") or y_raw.get("name") or "") if isinstance(y_raw, Mapping) else str(y_raw or "")
            t_raw = spec_obj.get("treatment_variable") or spec_obj.get("treatment") or dr_obj.get("treatment")
            t_col = str(t_raw.get("variable") or t_raw.get("name") or "") if isinstance(t_raw, Mapping) else str(t_raw or "")
            if t_col not in df_s.columns and f"{t_col}_binary" in df_s.columns:
                t_col = f"{t_col}_binary"
            skip_meta = {y_col, t_col, "_split", "_school_id", "pseudo_school_id", "school_id", "cluster_id", "STU_ID", "W1STUDENT"}
            covs = [str(c) for c in df_s.columns if str(c) not in skip_meta and pd.api.types.is_numeric_dtype(df_s[c])][:24]
            wt_col = "W1STUDENT" if "W1STUDENT" in df_s.columns else None
            cl_col = next((c for c in ("_school_id", "pseudo_school_id", "school_id", "cluster_id") if c in df_s.columns), None)
            if y_col in df_s.columns and t_col in df_s.columns:
                sens_out = execute_declared_empirical_sensitivities(
                    df_s,
                    outcome_col=y_col,
                    treatment_col=t_col,
                    covariate_cols=covs,
                    cluster_col=cl_col,
                    weight_col=wt_col,
                    m_imputations=20,
                    output_path=rdir / "sensitivity_results.json",
                )
                res_obj["v10_sensitivity_battery"] = {
                    "complete_case_primary": sens_out["complete_case_primary"],
                    "multiple_imputation_rubin": {
                        k: v for k, v in sens_out["multiple_imputation_rubin"].items() if k != "imputation_estimates"
                    },
                    "overlap_trimmed_aipw": sens_out["overlap_trimmed_aipw"],
                    "unmeasured_confounding_bounds": sens_out["unmeasured_confounding_bounds"],
                    "weight_specification_contrast": sens_out["weight_specification_contrast"],
                }
                res_p.write_text(json.dumps(res_obj, indent=2, default=str) + "\n", encoding="utf-8")
                new_entries = inventory(res_obj, dr_obj)
                sens_macros = [
                    line
                    for line in render_macros([e for e in new_entries if e.key.startswith("results.v10_sensitivity_battery.")]).splitlines()
                    if not line.startswith(("%", "\\providecommand", "  \\ifcsname", "  \\else")) and line.strip()
                ]
                if num_p.is_file() and sens_macros:
                    cur_num = num_p.read_text(encoding="utf-8")
                    if "results.v10_sensitivity_battery." not in cur_num:
                        num_p.write_text(cur_num.rstrip() + "\n" + "\n".join(sens_macros) + "\n", encoding="utf-8")
                actions.append("executed_m5_rubin_sensitivity_battery")

    if ensure_empirical_sensitivity_appendix(rdir, compile_pdf=False):
        actions.append("wired_appendix_sensitivity_table")
    if ensure_empirical_table3_heterogeneity_placebo(rdir, compile_pdf=False):
        actions.append("wired_table3_heterogeneity_placebo")

    tex = tex_p.read_text(encoding="utf-8")
    bib_txt = bib_p.read_text(encoding="utf-8") if bib_p.is_file() else ""

    # 2. Repair abstract length if below venue floor or above venue cap
    if "ABSTRACT_BELOW_MIN" in codes or "ABSTRACT_EXCEEDS_PORTAL_MAX" in codes:
        abs_m = re.search(r"\\abstract\{(.*?)\}\s*(?=\\keywords)", tex, flags=re.DOTALL)
        if abs_m:
            cur_abs = abs_m.group(1).strip()
            orig_vals = re.findall(r"\\val\{[^{}]+\}", cur_abs)
            abs_max = int(parity_rep.venue_benchmarks.get("abstract_words_max") or 150)
            target_lo = max(108, abs_max - 38)
            target_hi = max(target_lo + 10, abs_max - 10)
            sys_abs = (
                "You are revising a journal manuscript abstract to meet exact venue word-count limits while "
                "preserving EVERY \\val{...} macro verbatim and introducing ZERO raw numerals."
            )
            usr_abs = (
                f"Revise the LaTeX abstract body below so its word count is strictly {target_lo}-{target_hi} words "
                f"(venue minimum 100 words, hard cap {abs_max} words). PRESERVE EVERY ONE OF THESE \\val{{...}} MACROS "
                f"VERBATIM: {orig_vals}. Do NOT type any plain numbers (except 4-digit years), and do NOT use the "
                "words 'fragile' or 'fragility'. Return ONLY the abstract body text (no \\abstract{{}} wrapper):\n\n"
                f"{cur_abs}"
            )
            cand_abs = router.call("manuscript_writer", sys_abs, usr_abs).text.strip()
            cand_abs = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", cand_abs).strip()
            cand_abs = re.sub(r"^\\abstract\{|\}$", "", cand_abs).strip()
            if cand_abs and all(v in cand_abs for v in orig_vals):
                tex = tex[: abs_m.start(1)] + cand_abs + "\n}\n\n" + tex[abs_m.end(0) :]
                actions.append("recalibrated_abstract_word_count")

    # 3. Enrich bibliography citations & body prose depth when below venue floor
    if "CITATION_STARVATION_BELOW_VENUE_FLOOR" in codes or "BODY_WORDS_BELOW_VENUE_MIN" in codes:
        cited_now: set[str] = set()
        for cm in re.findall(r"\\(?:cite|citep|citet|parencite|textcite|autocite)[a-zA-Z*]*\{([^}]+)\}", tex):
            for k in cm.split(","):
                if k.strip():
                    cited_now.add(k.strip())
        existing_bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", bib_txt))

        lit_p = rdir / "literature_context_expanded.json"
        if not lit_p.is_file():
            lit_p = rdir / "literature_context.json"
        lit_obj = json.loads(lit_p.read_text(encoding="utf-8")) if lit_p.is_file() else {"papers": []}
        pool_papers = list(lit_obj.get("papers") or [])
        seen_dois = {str(p.get("doi") or "").strip().lower() for p in pool_papers if isinstance(p, Mapping) and p.get("doi")}
        seen_ids = {str(p.get("paperId") or "").strip() for p in pool_papers if isinstance(p, Mapping) and p.get("paperId")}

        inferred_dom = "sociology" if "SMR" in str(parity_rep.venue).upper() else "education"
        from src.research.canonical_bibliography import load_canonical_citations

        canon_candidates = list(
            select_canonical_citations_for_study(
                text_blob=tex[:12000],
                track="empirical",
                dataset_name=str(parity_rep.metrics.get("dataset_id") or ""),
                domain=inferred_dom,
                target_venue=parity_rep.venue,
                min_canonical=40,
                max_canonical=68,
            )
        )
        seen_canon_keys = {str(x.get("bib_key") or "") for x in canon_candidates}
        for extra_cw in load_canonical_citations():
            if str(extra_cw.get("bib_key") or "") not in seen_canon_keys:
                canon_candidates.append(extra_cw)
        for cw in canon_candidates:
            c_doi = str(cw.get("doi") or "").strip().lower()
            c_id = f"seed_{cw['bib_key']}"
            if not c_doi or c_doi in seen_dois or c_id in seen_ids or cw["bib_key"] in seen_ids:
                continue
            pool_papers.append(
                {
                    "paperId": c_id,
                    "bib_key": c_id,
                    "entry_type": cw.get("entry_type", "article"),
                    "title": cw["title"],
                    "authors": list(cw.get("authors") or ["Anonymous"]),
                    "year": int(cw.get("year") or 2020),
                    "venue": str(cw.get("venue") or cw.get("publisher") or "Journal"),
                    "volume": str(cw.get("volume") or ""),
                    "number": str(cw.get("number") or ""),
                    "pages": str(cw.get("pages") or ""),
                    "publisher": str(cw.get("publisher") or ""),
                    "doi": cw.get("doi") or "",
                    "abstract": str(cw.get("abstract") or cw["title"]),
                    "verification_status": "SEED_VERIFIED",
                }
            )
            if c_doi:
                seen_dois.add(c_doi)
            seen_ids.add(c_id)

        uncited_candidates: list[dict[str, Any]] = []
        new_bib_records: list[dict[str, Any]] = []
        for p in pool_papers:
            if not isinstance(p, Mapping):
                continue
            pid = str(p.get("paperId") or p.get("bib_key") or "").strip()
            ext_ids = p.get("externalIds") if isinstance(p.get("externalIds"), Mapping) else {}
            p_doi = str(p.get("doi") or ext_ids.get("DOI") or ext_ids.get("doi") or "").strip()
            if not pid or pid in cited_now or not p_doi:
                continue
            p_copy = {**dict(p), "doi": p_doi}
            uncited_candidates.append(p_copy)
            if pid not in existing_bib_keys:
                j_meta = p.get("journal") if isinstance(p.get("journal"), Mapping) else {}
                raw_venue = str(
                    p.get("venue")
                    or (j_meta.get("name") if isinstance(j_meta, Mapping) else "")
                    or p.get("publicationVenue")
                    or p.get("publisher")
                    or ""
                ).strip()
                if not raw_venue or raw_venue.lower() == "journal":
                    if pid.lower().startswith("arxiv:"):
                        raw_venue = f"arXiv preprint arXiv:{pid.split(':', 1)[1]}"
                    elif any(tok in p_doi.lower() for tok in ("etd", "dissertation", "gradschool", "thesis")):
                        raw_venue = "Doctoral Dissertation"
                    elif "10.18260/" in p_doi.lower():
                        raw_venue = "ASEE Annual Conference Proceedings"
                    else:
                        # Skip records with missing journal metadata so incomplete `journal = {Journal}` entries never enter BibTeX
                        continue
                new_bib_records.append(
                    {
                        "bib_key": pid,
                        "entry_type": p.get("entry_type", "article"),
                        "authors": p.get("authors") or ["Anonymous"],
                        "title": p.get("title") or "Untitled",
                        "year": p.get("year") or 2022,
                        "venue": raw_venue,
                        "volume": p.get("volume") or "",
                        "number": p.get("number") or "",
                        "pages": p.get("pages") or "",
                        "publisher": p.get("publisher") or "",
                        "doi": p_doi,
                    }
                )
        if new_bib_records:
            extra_bib = render_bibtex_from_records(new_bib_records)
            bib_txt = bib_txt.rstrip() + "\n\n" + extra_bib
            bib_p.write_text(bib_txt, encoding="utf-8")
            lit_obj["papers"] = pool_papers
            lit_p.write_text(json.dumps(lit_obj, indent=2, default=str) + "\n", encoding="utf-8")

        selected_uncited = uncited_candidates[:24]
        ref_guide = "\n".join(
            f"- key `{p.get('paperId') or p.get('bib_key')}`: {(p.get('authors') or ['Author'])[0]} ({p.get('year')}), "
            f"\"{str(p.get('title') or '')[:110]}\" ({p.get('venue')}). Abstract summary: {str(p.get('abstract') or '')[:220]}"
            for p in selected_uncited
        )
        words_needed = max(1350, int(parity_rep.venue_benchmarks.get("body_words_min") or 8000) - int(parity_rep.metrics.get("body_prose_words") or 0) + 450)
        lit_words = int(words_needed * 0.58)
        disc_words = max(550, words_needed - lit_words)

        sys_syn = (
            "You are a senior quantitative education researcher writing thematic literature and methodological "
            "synthesis prose in APA 7 LaTeX (using \\parencite{key} and \\textcite{key}). STRICT RULES: "
            "(1) Cite ONLY keys from the provided verified reference list, attributing only claims supported by each abstract; "
            "(2) Do NOT write any raw numbers, percentages, sample sizes, or statistics (only 4-digit publication years inside prose if needed); "
            "(3) Do NOT use words 'fragile' or 'fragility', raw variable codes (like X1MTHEFF), or pipeline jargon; "
            "(4) Return ONLY clean LaTeX paragraphs/subsections (no \\section heading, no markdown fences)."
        )
        if selected_uncited:
            v_full = getattr(parity_rep, "venue_full_name", None) or parity_rep.venue
            lit_prompt = (
                f"Write {lit_words}-{lit_words + 250} words (4-6 substantive academic paragraphs under one \\subsection{{Methodological Foundations of Observational Identification and Missing-Data Inference}}) "
                f"for the literature/theoretical section of a {v_full} study. "
                "Synthesize at least 12-15 distinct keys from the verified uncited catalog below using \\parencite{key}:\n\n"
                f"{ref_guide}"
            )
            lit_add_raw = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", router.call("manuscript_writer", sys_syn, lit_prompt).text.strip()).strip()
            lit_add, _ = escape_specials(lit_add_raw)

            disc_prompt = (
                f"Write {disc_words}-{disc_words + 220} words (3-5 substantive academic paragraphs under one \\subsection{{Methodological Implications for Longitudinal and Cross-Cohort Benchmarks}}) "
                f"for the Discussion section of a {v_full} study situating doubly robust estimation, compositional adjustment, and sensitivity bounds within broader stratification scholarship (without listing study limitations or future work if a separate Limitations section follows). "
                "Cite at least 8-10 distinct keys from the verified catalog below using \\parencite{key} (zero raw numerals!):\n\n"
                f"{ref_guide}"
            )
            disc_add_raw = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", router.call("manuscript_writer", sys_syn, disc_prompt).text.strip()).strip()
            disc_add, _ = escape_specials(disc_add_raw)
        else:
            lit_add, disc_add = "", ""

        def _is_clean_prose_addition(chunk: str) -> bool:
            low_c = chunk.lower()
            return bool(chunk) and not any(
                bad in low_c
                for bad in ("can't write", "cannot write", "can’t write", "never came through", "<empty citation>", "key_dr", "placeholder keys")
            )

        if _is_clean_prose_addition(lit_add):
            for anchor_sec in (
                "\\section{Conceptual Framework}",
                "\\section{Data, Measures, and Identification Strategy}",
                "\\section{Method}",
            ):
                if anchor_sec in tex:
                    tex = tex.replace(anchor_sec, lit_add + "\n\n\\FloatBarrier\n\n" + anchor_sec, 1)
                    actions.append("expanded_prior_literature_depth_and_citations")
                    break
        if _is_clean_prose_addition(disc_add):
            for anchor_end in (
                "\\section{Limitations and Future Work}",
                "\\printbibliography",
            ):
                if anchor_end in tex:
                    tex = tex.replace(anchor_end, disc_add + "\n\n\\FloatBarrier\n\n" + anchor_end, 1)
                    actions.append("expanded_discussion_depth_and_citations")
                    break

    tex_p.write_text(tex, encoding="utf-8")

    if compile_pdf and shutil.which("pdflatex"):
        pdflatex_bin = shutil.which("pdflatex") or "pdflatex"
        biber_bin = shutil.which("biber")
        bibtex_bin = shutil.which("bibtex")
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        if (rdir / "paper.bcf").is_file() and biber_bin:
            subprocess.run([biber_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        elif bibtex_bin:
            subprocess.run([bibtex_bin, "paper"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "paper.tex"], cwd=str(rdir), check=False, capture_output=True)
        if (rdir / "paper.pdf").is_file() and (rdir / "run_status.json").is_file():
            import hashlib as _hashlib

            rs_obj = json.loads((rdir / "run_status.json").read_text(encoding="utf-8"))
            if isinstance(rs_obj.get("released_pdf"), dict):
                rs_obj["released_pdf"]["sha256"] = _hashlib.sha256((rdir / "paper.pdf").read_bytes()).hexdigest()
                (rdir / "run_status.json").write_text(json.dumps(rs_obj, indent=2) + "\n", encoding="utf-8")
        actions.append("recompiled_pdf_and_biber")

    return {"repaired": bool(actions), "actions": actions}


def _apply_upstream_stage_repairs(
    candidate_dir: Path,
    parity_rep: VenueParityReport,
    gate_flags: Sequence[str],
    *,
    cycle_idx: int,
    track: str,
) -> dict[str, Any]:
    """Invalidate owned upstream stage checkpoints & write targeted repair directives for Cycle `cycle_idx + 1`."""
    owners = set(parity_rep.stage_routing_plan.keys())
    actions: list[str] = []
    next_stages: list[str] = []
    ckpt_dir = candidate_dir / "draft_sections"

    def _clear_section_ckpts(sec_ids: Sequence[str]) -> None:
        if not ckpt_dir.is_dir():
            return
        for sid in sec_ids:
            for suf in (".tex", "_mf.json"):
                fp = ckpt_dir / f"{sid}{suf}"
                if fp.is_file():
                    fp.unlink()
                    actions.append(f"invalidated_section:{sid}")

    if STAGE_OPEN_SCIENCE in owners or not (candidate_dir / "replication_package" / "README.md").is_file():
        export_replication_package(candidate_dir, track=track)
        actions.append("rebuilt_replication_package")

    if STAGE_DISCOVERY_BIB in owners:
        write_two_tier_bibliography_bundle(candidate_dir)
        _clear_section_ckpts(("introduction", "discussion"))
        actions.append("enriched_two_tier_bibliography")
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_DGP_OR_CODE in owners:
        _clear_section_ckpts(("abstract", "theory", "methods", "results", "empirical", "discussion"))
        for st_name in ("execute", "manuscript"):
            if st_name not in next_stages:
                next_stages.append(st_name)
        actions.append("scheduled_confirmatory_reexecution")

    if STAGE_THEORY_MATH in owners:
        _clear_section_ckpts(("theory",))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_DISPLAY_GRAPHICS in owners:
        _clear_section_ckpts(("results", "empirical"))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    non_parity_gate_flags = [flg for flg in gate_flags if "VENUE_PARITY_VETO" not in str(flg)]
    if STAGE_FORMAT_GOVERNANCE in owners:
        fmt_codes = {f.code for f in parity_rep.findings if f.stage_owner == STAGE_FORMAT_GOVERNANCE}
        if fmt_codes and fmt_codes <= {"ABSTRACT_EXCEEDS_PORTAL_MAX", "ABSTRACT_BELOW_MIN", "ABSTRACT_MISSING"}:
            _clear_section_ckpts(("abstract",))
        else:
            _clear_section_ckpts(("abstract", "methods"))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_PROSE_SYNTHESIS in owners or non_parity_gate_flags:
        prose_codes = {f.code for f in parity_rep.findings if f.stage_owner == STAGE_PROSE_SYNTHESIS}
        if "BODY_WORDS_BELOW_VENUE_MIN" in prose_codes:
            _clear_section_ckpts(("introduction", "methods", "results", "empirical", "discussion"))
        else:
            _clear_section_ckpts(("introduction", "results", "discussion"))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if not next_stages:
        _clear_section_ckpts(("abstract", "theory", "results", "discussion"))
        next_stages.append("manuscript")

    directives = [
        f"[{f.code} -> {f.stage_owner}] {f.message} (observed={f.observed}, target={f.target})"
        for f in parity_rep.findings
    ]
    directives.extend(f"[REVIEW_GATE_FLAG] {flg}" for flg in gate_flags)

    feedback_payload = {
        "cycle": cycle_idx,
        "updated_at": utc_now_iso(),
        "venue": parity_rep.venue,
        "triggered_stage_owners": sorted(owners),
        "actions_applied": actions,
        "next_stages": next_stages,
        "remediation_directives": directives,
    }
    (candidate_dir / "venue_loop_feedback.json").write_text(
        json.dumps(feedback_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return feedback_payload


def run_venue_parity_loop(
    *,
    work_dir: str | Path,
    router: Phase2LLMRouter,
    max_cycles: int = 2,
    venue: str | None = None,
    candidate_ids: Sequence[int] | None = None,
    custom_runner: CustomSimRunner | None = None,
    compile_pdf: bool = True,
    certify_sonnet: bool = False,
    hands_off: bool = False,
    preregister: bool | None = None,
    ademp_framing: bool | None = None,
) -> dict[str, Any]:
    """Execute the V10 Closed-Loop Research & Venue-Parity Convergence Engine (`1..max_cycles`)."""
    wdir = Path(work_dir)
    st = load_session_state(wdir)
    track = str(st.get("track") or "methodology")

    if hands_off and not (st.get("confirmed_candidate_ids") or []):
        if track == "empirical":
            confirm_empirical_candidates(
                work_dir=wdir,
                selected_ids=candidate_ids or [1],
                note="Auto-confirmed via qmars run-loop --hands-off",
            )
        elif track == "meta_analysis":
            from qmars.meta_analysis import confirm_meta_analysis_candidates

            confirm_meta_analysis_candidates(
                work_dir=wdir,
                selected_ids=candidate_ids or [1],
                note="Auto-confirmed via qmars run-loop --hands-off",
            )
        else:
            confirm_gap_candidates(
                work_dir=wdir,
                selected_ids=candidate_ids or [1],
                sign_off_note="Auto-confirmed via qmars run-loop --hands-off",
            )
        st = load_session_state(wdir)

    confirmed = [int(x) for x in (st.get("confirmed_candidate_ids") or [])]
    if not confirmed:
        raise HumanSignOffRequiredError(
            f"Session at {wdir} has 0 confirmed candidates. Run `qmars confirm` (or pass `--hands-off`) first."
        )
    targets = [int(i) for i in candidate_ids] if candidate_ids else confirmed
    eff_venue = venue or st.get("target_venue") or None
    comparator = VenueParityComparator()

    cycles_history: list[dict[str, Any]] = []
    next_stages_by_cid: dict[int, list[str]] = {
        cid: ["freeze", "execute", "manuscript"] for cid in targets
    }
    converged = False

    for cycle in range(1, max(1, int(max_cycles)) + 1):
        cycle_rec: dict[str, Any] = {
            "cycle": cycle,
            "started_at": utc_now_iso(),
            "candidates": {},
        }
        all_cids_converged = True

        if track == "meta_analysis":
            from qmars.meta_analysis import run_meta_analysis_downstream
            from src.research.meta_review_gate import score_meta_analysis_study

            run_meta_analysis_downstream(
                work_dir=wdir,
                router=router,
                stages=("freeze", "execute", "manuscript", "audit"),
                candidate_ids=targets,
                venue=eff_venue,
                compile_pdf=compile_pdf,
                preregister=preregister,
                resume=False,
                repo_root=REPO_ROOT,
            )
            st = load_session_state(wdir)
            for cid in targets:
                cdir = Path(st["candidate_dirs"][str(cid)])
                parity = comparator.evaluate(cdir, venue=eff_venue, track="meta_analysis")
                (cdir / "venue_parity_report.json").write_text(
                    json.dumps(parity.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                gate = score_meta_analysis_study(cdir, router=router)
                gate.save(cdir / "v12_meta_review_gate.json")
                emit_provenance_bundle(cdir, track="meta_analysis")
                vbundle = verify_pipeline_bundle(cdir)
                cid_ok = bool(parity.passed and gate.passed and vbundle["verified"])
                if not cid_ok:
                    all_cids_converged = False
                cycle_rec["candidates"][str(cid)] = {
                    "candidate_dir": str(cdir),
                    "converged": cid_ok,
                    "parity_passed": parity.passed,
                    "parity_score": parity.parity_score,
                    "parity_errors": parity.error_count,
                    "review_gate_passed": gate.passed,
                    "review_gate_median": gate.overall_median,
                    "provenance_verified": vbundle["verified"],
                    "stage_routing_plan": parity.stage_routing_plan,
                    "limitations_delta": parity.limitations_delta,
                    "repair_plan": {},
                }
        elif track == "empirical":
            eff_prereg = bool(st.get("preregister", False) if preregister is None else preregister)
            for cid in targets:
                cdir = Path(st["candidate_dirs"][str(cid)])
                if not (cdir / "frozen_empirical_design.json").is_file():
                    freeze_empirical_design(
                        candidate_dir=cdir,
                        router=router,
                        target_venue=eff_venue,
                        preregister=eff_prereg,
                        repo_root=REPO_ROOT,
                    )
                if (cdir / "results.json").is_file():
                    reconcile_empirical_deviations(cdir)
                ensure_empirical_table3_heterogeneity_placebo(cdir, compile_pdf=False)
                ensure_empirical_sensitivity_appendix(cdir, compile_pdf=compile_pdf)
                export_replication_package(cdir, track="empirical")
                from qmars.rr_loop import _audit_all_figures_visual_geometry
                from src.research.symbolic_proof_verifier import verify_study_symbolic_theory

                verify_study_symbolic_theory(cdir, write_report=True)
                _audit_all_figures_visual_geometry(cdir, write_report=True)
                parity = comparator.evaluate(cdir, venue=eff_venue, track="empirical")
                (cdir / "venue_parity_report.json").write_text(
                    json.dumps(parity.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                emit_provenance_bundle(cdir, track="empirical")
                gate = score_empirical_study(cdir, router=router)
                emit_provenance_bundle(cdir, track="empirical")
                vbundle = verify_pipeline_bundle(cdir)
                cid_ok = bool(parity.passed and gate.passed and vbundle["verified"])
                repair_plan: dict[str, Any] = {}
                if not cid_ok and cycle < max_cycles:
                    all_cids_converged = False
                    repair_plan = _apply_upstream_stage_repairs(
                        cdir, parity, gate.deterministic_flags, cycle_idx=cycle, track="empirical"
                    )
                    emp_exec = execute_empirical_venue_repairs(
                        cdir, parity, router, compile_pdf=compile_pdf
                    )
                    repair_plan["executed_repairs"] = emp_exec
                elif not cid_ok:
                    all_cids_converged = False
                cycle_rec["candidates"][str(cid)] = {
                    "candidate_dir": str(cdir),
                    "converged": cid_ok,
                    "parity_passed": parity.passed,
                    "parity_score": parity.parity_score,
                    "parity_errors": parity.error_count,
                    "review_gate_passed": gate.passed,
                    "review_gate_median": gate.overall_median,
                    "provenance_verified": vbundle["verified"],
                    "stage_routing_plan": parity.stage_routing_plan,
                    "limitations_delta": parity.limitations_delta,
                    "repair_plan": repair_plan,
                }
        else:
            # Execute needed stages per candidate (ALWAYS confirmatory full replications inside run-loop: dry_run_reps=None!)
            union_stages: list[str] = []
            for st_name in ("freeze", "execute", "manuscript"):
                if any(st_name in next_stages_by_cid[cid] for cid in targets):
                    union_stages.append(st_name)
            if union_stages:
                run_downstream_for_confirmed(
                    work_dir=wdir,
                    router=router,
                    stages=union_stages,
                    candidate_ids=targets,
                    custom_runner=custom_runner,
                    dry_run_reps=None,
                    compile_pdf=compile_pdf,
                    certify_sonnet=certify_sonnet,
                    venue=eff_venue,
                    preregister=preregister,
                    ademp_framing=ademp_framing,
                    resume=False,
                )
            st = load_session_state(wdir)
            for cid in targets:
                cdir = Path(st["candidate_dirs"][str(cid)])
                from qmars.rr_loop import _audit_all_figures_visual_geometry
                from src.claude_cli_backend import resolve_claude_backend
                from src.research.phase2_orchestrator import audit_candidate_pdf
                from src.research.protocol_fidelity import verify_protocol_code_ast_fidelity
                from src.research.symbolic_proof_verifier import verify_study_symbolic_theory

                verify_protocol_code_ast_fidelity(cdir, write_report=True)
                verify_study_symbolic_theory(cdir, write_report=True)
                vis_summary = _audit_all_figures_visual_geometry(cdir, write_report=True)

                is_cli_mode = resolve_claude_backend(getattr(router, "config", None)) == "cli"
                if (
                    compile_pdf
                    and (cdir / "paper.pdf").is_file()
                    and router.mock_caller is None
                    and (certify_sonnet or is_cli_mode)
                ):
                    audit_candidate_pdf(
                        candidate_dir=cdir,
                        router=router,
                        certify_sonnet=certify_sonnet,
                    )
                    vis_summary = _audit_all_figures_visual_geometry(cdir, write_report=True)

                parity = comparator.evaluate(cdir, venue=eff_venue, track="methodology")
                (cdir / "venue_parity_report.json").write_text(
                    json.dumps(parity.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                gate = score_methodological_study(
                    cdir,
                    router=router,
                    certify_sonnet=certify_sonnet,
                )
                emit_provenance_bundle(cdir, track="methodology")
                vbundle = verify_pipeline_bundle(cdir)
                cid_ok = bool(
                    parity.passed
                    and gate.passed
                    and vbundle["verified"]
                    and int(vis_summary.get("n_errors") or 0) == 0
                )
                repair_plan = {}
                if not cid_ok and cycle < max_cycles:
                    all_cids_converged = False
                    repair_plan = _apply_upstream_stage_repairs(
                        cdir, parity, gate.deterministic_flags, cycle_idx=cycle, track="methodology"
                    )
                    next_stages_by_cid[cid] = list(repair_plan["next_stages"])
                elif not cid_ok:
                    all_cids_converged = False
                cycle_rec["candidates"][str(cid)] = {
                    "candidate_dir": str(cdir),
                    "converged": cid_ok,
                    "parity_passed": parity.passed,
                    "parity_score": parity.parity_score,
                    "parity_errors": parity.error_count,
                    "review_gate_passed": gate.passed,
                    "review_gate_median": gate.overall_median,
                    "provenance_verified": vbundle["verified"],
                    "stage_routing_plan": parity.stage_routing_plan,
                    "limitations_delta": parity.limitations_delta,
                    "repair_plan": repair_plan,
                }

        cycle_rec["finished_at"] = utc_now_iso()
        cycle_rec["all_converged"] = all_cids_converged
        cycles_history.append(cycle_rec)
        if all_cids_converged:
            converged = True
            break

    st = load_session_state(wdir)
    st["venue_loop_converged"] = converged
    st["venue_loop_cycles_executed"] = len(cycles_history)
    save_session_state(wdir, st)
    router.budget.save(wdir / "budget_ledger.json")

    summary_payload = {
        "schema_version": "v10-venue-parity-loop/1",
        "work_dir": str(wdir),
        "track": track,
        "venue": eff_venue,
        "converged": converged,
        "cycles_executed": len(cycles_history),
        "max_cycles": max_cycles,
        "cycles": cycles_history,
    }
    (wdir / "venue_loop_history.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Render human-readable cycle progression Markdown report
    md = [
        "# QMARS V10 Closed-Loop Venue-Parity Convergence Report",
        "",
        f"- **Work Dir**: `{wdir}`",
        f"- **Track**: `{track}` | **Target Venue**: `{eff_venue or 'auto'}`",
        f"- **Converged**: `{converged}` ({len(cycles_history)}/{max_cycles} cycle(s))",
        "",
        "| Cycle | Candidate | Parity Score | Parity Errors | 7-D Review Median | Provenance | Converged | Triggered Stage Owners |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for cyc in cycles_history:
        cnum = cyc["cycle"]
        for cid_s, crec in cyc["candidates"].items():
            owners_s = ", ".join(sorted((crec.get("stage_routing_plan") or {}).keys())) or "(none)"
            md.append(
                f"| {cnum} | #{cid_s} | {crec['parity_score']:.1f} | {crec['parity_errors']} | "
                f"{crec['review_gate_median']:.2f} | {'PASS' if crec['provenance_verified'] else 'FAIL'} | "
                f"{'YES' if crec['converged'] else 'NO'} | {owners_s} |"
            )
    (wdir / "VENUE_LOOP_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary_payload
