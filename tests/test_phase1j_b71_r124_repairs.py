"""Phase 1j Batch 71: Round 124 root-cause repairs (B71-1..B71-3 + Commit 3).

Synthetic fixtures only (gen_...), zero hand-written survey variable names, zero
local paths, zero non-ASCII bytes, zero tabs. Every test cleans up active registries.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml

from src import (
    dataset_texts,
    invariants,
    journal_format,
    number_audit,
    numbers,
    prose_checks,
    prose_style,
    registry_resolver,
    released_facts,
    tables,
)


def _demo_registry() -> dict[str, Any]:
    return {
        "name": "gen_anx_demo",
        "display_name": "International Student Survey 2022 (Demo Extract)",
        "data_file": "gen_anx_demo/demo.sav",
        "levels": {"student": 4552},
        "temporal_order": ["wave_a"],
        "survey_design": {
            "weights": {"available": False, "reason": "absent from extract"},
            "replicate_weights": {"available": False, "reason": "absent from extract"},
            "cluster": {"available": True, "id_variable": "SCH_CODE"},
        },
        "missingness": {"sentinel_codes_or_labels": [99, "Missing"]},
        "item_banks": {
            "anx_bank": {
                "items": ["IT_QA", "IT_QB", "IT_QC", "IT_QD", "IT_QE", "IT_QF"],
                "item_labels": {
                    "IT_QA": "I often worry that it will be difficult for me in mathematics classes",
                    "IT_QB": "I get very tense when I have to do mathematics homework",
                    "IT_QC": "I get very nervous doing mathematics problems",
                    "IT_QD": "I feel helpless when doing a mathematics problem",
                    "IT_QE": "I worry that I will get poor marks in mathematics",
                    "IT_QF": "I feel anxious about failing in mathematics",
                },
                "response_labels": {
                    "1": "Strongly agree",
                    "2": "Agree",
                    "3": "Disagree",
                    "4": "Strongly disagree",
                },
            }
        },
        "variables": {
            "outcomes": [{"name": "IT_QA", "type": "ordinal", "wave": "wave_a"}],
            "predictors": {
                "background": [
                    {
                        "name": "GRP_SEX",
                        "label": "Student Gender",
                        "type": "categorical",
                        "wave": "wave_a",
                        "protected_attribute": True,
                    }
                ]
            },
        },
    }


@contextmanager
def _activate(tmp_path: Path, sub: str = "gen_run") -> Iterator[Path]:
    folder = tmp_path / sub
    folder.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_dump(_demo_registry(), sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(raw)
    rec = {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": "registry.yaml",
    }
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with registry_resolver.activated(folder, rec):
            yield folder
    finally:
        if gc_was_enabled:
            gc.enable()


def _demo_results() -> dict[str, Any]:
    return {
        "scale_name": "Mathematics Anxiety",
        "measurement_results": {
            "invariance_rule": {
                "thresholds": {"delta_cfi": -0.01, "delta_rmsea": 0.015, "configural_cfi": 0.90}
            },
            "P1_ctt": {
                "n_persons": 4190,
                "n_complete": 0,
                "cronbach_alpha": 0.921,
                "items": [
                    {"item": "IT_QA", "mean": 2.35, "sd": 0.94, "item_total_r": 0.77, "item_total_r_n": 3460, "n_used": 3461, "in_alpha": True},
                    {"item": "IT_QB", "mean": 2.59, "sd": 0.91, "item_total_r": 0.79, "item_total_r_n": 3465, "n_used": 3465, "in_alpha": True},
                    {"item": "IT_QC", "mean": 2.66, "sd": 0.89, "item_total_r": 0.81, "item_total_r_n": 3470, "n_used": 3470, "in_alpha": True},
                    {"item": "IT_QD", "mean": 2.76, "sd": 0.88, "item_total_r": 0.75, "item_total_r_n": 3505, "n_used": 3506, "in_alpha": True},
                    {"item": "IT_QE", "mean": 2.30, "sd": 0.97, "item_total_r": 0.80, "item_total_r_n": 3458, "n_used": 3460, "in_alpha": True},
                    {"item": "IT_QF", "mean": 2.33, "sd": 1.01, "item_total_r": 0.78, "item_total_r_n": 3501, "n_used": 3502, "in_alpha": True},
                ],
            },
            "P2_omega": {"omega_total": 0.951},
            "P3_cfa": {
                "n": 4190,
                "empirical_residual_corr_max_abs": 0.089,
                "fit": {
                    "cfi": 0.99474474,
                    "tli": 0.99124124,
                    "rmsea": 0.14649852,
                    "srmr": 0.05270722,
                    "chisq": 818.13190951,
                    "df": 9,
                    "pvalue": 0.0,
                },
                "fit_robust": {
                    "cfi.robust": 0.985,
                    "tli.robust": 0.975,
                    "rmsea.robust": 0.162,
                },
                "fit_rule": {
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                    "cfi_pass": True,
                    "tli_pass": True,
                    "tli_adequate_pass": True,
                    "rmsea_pass": False,
                    "srmr_pass": True,
                    "overall_pass": False,
                },
                "loadings": [
                    {"item": "IT_QA", "est_std": 0.848, "se": 0.005},
                    {"item": "IT_QB", "est_std": 0.869, "se": 0.005},
                    {"item": "IT_QC", "est_std": 0.893, "se": 0.004},
                    {"item": "IT_QD", "est_std": 0.844, "se": 0.005},
                    {"item": "IT_QE", "est_std": 0.903, "se": 0.004},
                    {"item": "IT_QF", "est_std": 0.887, "se": 0.005},
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "n": 4190,
                "fit": {
                    "cfi": 0.92204006,
                    "tli": 0.87006676,
                    "rmsea": 0.16838869,
                    "srmr": 0.04334414,
                    "chisq": 1078.25770178,
                    "df": 9,
                    "pvalue": 0.0,
                },
                "fit_rule": {
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                    "cfi_pass": False,
                    "tli_pass": False,
                    "tli_adequate_pass": False,
                    "rmsea_pass": False,
                    "srmr_pass": True,
                    "overall_pass": False,
                },
            },
            "P5_dif": {
                "GRP_SEX": {
                    "n": 4177,
                    "method": "available_rest_mean",
                    "min_rest_items": 3,
                    "min_observed_items": 4,
                    "n_dropped_missing_group": 5,
                    "n_dropped_other_levels": 0,
                    "n_dropped_sparse_rest": 8,
                    "groups": {"1": 2088, "2": 2089},
                    "rule": {
                        "thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}
                    },
                    "items": [
                        {"item": "IT_QA", "delta_pseudo_r2": 4.165e-05, "p_overall": 0.828, "p_uniform": 0.710, "flagged": False},
                        {"item": "IT_QB", "delta_pseudo_r2": 0.0007, "p_overall": 0.049, "p_uniform": 0.060, "flagged": False},
                        {"item": "IT_QC", "delta_pseudo_r2": 0.0015, "p_overall": 0.0012, "p_uniform": 0.002, "flagged": False},
                        {"item": "IT_QD", "delta_pseudo_r2": 0.0003, "p_overall": 0.239, "p_uniform": 0.300, "flagged": False},
                        {"item": "IT_QE", "delta_pseudo_r2": 0.0014, "p_overall": 0.0011, "p_uniform": 0.003, "flagged": False},
                        {"item": "IT_QF", "delta_pseudo_r2": 0.0036, "p_overall": 0.00012, "p_uniform": 0.00008, "flagged": False},
                    ],
                }
            },
            "P6_invariance": {
                "GRP_SEX": {
                    "n_analyzed": 4185,
                    "n_dropped_missing_group": 5,
                    "n_dropped_other_levels": 0,
                    "group_counts": {"1": 2092, "2": 2093},
                    "highest_level_held": "scalar",
                    "steps": [
                        {
                            "step": "configural",
                            "converged": True,
                            "fit": {"chisq": 854.25, "df": 18, "cfi": 0.99436, "tli": 0.99060, "rmsea": 0.14904, "srmr": 0.05545},
                        },
                        {
                            "step": "metric",
                            "converged": True,
                            "holds": True,
                            "fit": {"chisq": 882.54, "df": 23, "cfi": 0.99420, "tli": 0.99243, "rmsea": 0.13420, "srmr": 0.05610},
                            "delta_cfi": -0.00016,
                            "delta_rmsea": -0.01484,
                        },
                        {
                            "step": "scalar",
                            "converged": True,
                            "holds": True,
                            "fit": {"chisq": 891.68, "df": 34, "cfi": 0.99421, "tli": 0.99489, "rmsea": 0.11015, "srmr": 0.05620},
                            "delta_cfi": 1.256e-05,
                            "delta_rmsea": -0.02405,
                        },
                    ],
                }
            },
        },
    }


def _demo_data_report() -> dict[str, Any]:
    return {
        "original_n": 4552,
        "analytic_n": 4190,
        "n_dropped_all_items_missing": 362,
        "missingness_summary": {
            "IT_QA": {"pct_missing": 17.40},
            "IT_QB": {"pct_missing": 17.30},
            "IT_QC": {"pct_missing": 17.18},
            "IT_QD": {"pct_missing": 16.32},
            "IT_QE": {"pct_missing": 17.40},
            "IT_QF": {"pct_missing": 16.42},
        },
        "grouping_level_counts": {
            "GRP_SEX": {"1": {"n": 2092}, "2": {"n": 2093}, "_missing": 5}
        },
        "survey_design": {
            "weight_in_extract": False,
            "n_clusters_in_extract": 154,
        },
    }


def _write_run_files(folder: Path, res: dict[str, Any], dr: dict[str, Any], spec: dict[str, Any] | None = None) -> str:
    (folder / "results.json").write_text(json.dumps(res), encoding="utf-8")
    (folder / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
    if spec is not None:
        (folder / "research_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    ntex = numbers.render_macros(numbers.inventory(res, dr))
    (folder / "numbers.tex").write_text(ntex, encoding="utf-8")
    return ntex


def _assert_zero_contrast_hits(text: str) -> None:
    low = text.lower()
    for bad in ("rather than", ", not ", "and not ", "but not ", "instead of", "as opposed to"):
        assert bad not in low, f"unexpected contrast marker {bad!r} in {text!r}"
    assert sum(prose_style.contrast_family_member_counts(text).values()) == 0


def test_b71_1a_cfa_configural_misattribution_and_invariance_baseline_rebind(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex_abs = (
        "The configural model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} "
        "and SRMR \\val{results.measurement_results.P3_cfa.fit.srmr} "
        "but RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}."
    )
    tex_lim = (
        "The configural CFA also fails the study's own RMSEA rule at "
        "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so the scalar invariance "
        "we report rests on a baseline that does not fit acceptably by that index."
    )
    tex_valid_p6 = (
        "The configural model converged with a CFI of "
        "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.cfi}, "
        "whereas the single-group model reached \\val{results.measurement_results.P3_cfa.fit.cfi}. "
        "The configural model yields CFI \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.cfi} "
        "alongside \\val{results.measurement_results.P3_cfa.fit.cfi} in the single-group fit."
    )
    combined = f"{tex_abs}\n\n{tex_lim}\n\n{tex_valid_p6}"

    # Inactive registry: zero changes and zero conflicts
    assert registry_resolver.active() is None
    out_inactive, rec_inactive = prose_checks.repair_reader_prose_artifacts(combined, results=res)
    assert out_inactive == combined
    assert rec_inactive["total_rewrites"] == 0
    assert released_facts.claim_number_conflict_findings(combined, "", (), res, data_report=dr) == []

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(
            combined, ntex, (), res, data_report=dr, output_dir=str(folder)
        )
        assert len(confs) == 2

        repaired, rec = prose_checks.repair_reader_prose_artifacts(
            combined, str(folder), results=res
        )
        assert "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}" in repaired
        # M1: L550 keeps 'The configural CFA' and rebinds to P6_invariance.GRP_SEX.steps.0.fit.rmsea
        assert (
            "The configural CFA also fails the study's own RMSEA rule at "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so the scalar invariance"
        ) in repaired
        assert tex_valid_p6 in repaired
        assert rec["by_kind"].get("cfa_single_group_configural") == 2
        _assert_zero_contrast_hits(repaired)

        # 2-pass idempotency and 0 post-repair conflicts
        repaired2, rec2 = prose_checks.repair_reader_prose_artifacts(
            repaired, str(folder), results=res
        )
        assert repaired2 == repaired
        assert rec2["total_rewrites"] == 0
        assert (
            released_facts.claim_number_conflict_findings(
                repaired, ntex, (), res, data_report=dr, output_dir=str(folder)
            )
            == []
        )


def test_b71_1b_exact_approx_fit_swap_and_singular_plural_agreement(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex_both = (
        "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} "
        "and SRMR \\val{results.measurement_results.P3_cfa.fit.srmr} "
        "but RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
        "so exact fit fails while approximate fit passes."
    )
    tex_comp_only = (
        "The model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} "
        "but RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
        "so exact fit fails while approximate fit passes."
    )
    tex_chisq_ok = (
        "The model chi-square was \\val{results.measurement_results.P3_cfa.fit.chisq} "
        "(RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}), "
        "so exact fit fails while approximate fit passes."
    )

    assert prose_checks.repair_reader_prose_artifacts(tex_both, results=res)[0] == tex_both

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        assert len(released_facts.claim_number_conflict_findings(tex_both, ntex, (), res, data_report=dr, output_dir=str(folder))) == 1
        rep_both, _ = prose_checks.repair_reader_prose_artifacts(tex_both, str(folder), results=res)
        assert "so the RMSEA criterion fails while comparative and residual fit pass." in rep_both
        _assert_zero_contrast_hits(rep_both)

        rep_comp, _ = prose_checks.repair_reader_prose_artifacts(tex_comp_only, str(folder), results=res)
        assert "so the RMSEA criterion fails while comparative fit passes." in rep_comp

        # True chi-square exact-fit sentence stays untouched
        rep_chi, _ = prose_checks.repair_reader_prose_artifacts(tex_chisq_ok, str(folder), results=res)
        assert rep_chi == tex_chisq_ok
        assert released_facts.claim_number_conflict_findings(rep_both, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_1c_cfa_verdict_flip_count_and_adequate_tli_exemption(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex = (
        "The numeric model is worse than the ordinal model on three of the four indices. "
        "Treating four-category items as continuous therefore changes the fit verdict on "
        "three of the four indices, which is the divergence the ordinal estimator avoids. "
        "In a null test it does not change the fit verdict on three of the four indices."
    )

    assert prose_checks.repair_reader_prose_artifacts(tex, results=res)[0] == tex

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 1
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res)
        assert "worse than the ordinal model on three of the four indices." in rep
        assert "changes the fit verdict on two of the four indices" in rep
        assert "does not change the fit verdict on three of the four indices." in rep
        assert rec["by_kind"].get("cfa_verdict_flip_count") == 1
        assert released_facts.claim_number_conflict_findings(rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_2a_normalize_tex_units_small_p_shapes_and_threshold_exclusion(tmp_path: Path) -> None:
    res = copy.deepcopy(_demo_results())
    res["measurement_results"]["P5_dif"]["GRP_SEX"]["rule"]["thresholds"]["p_overall"] = 0.0005
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    tex = (
        "Chi-square with $p < \\val{results.measurement_results.P3_cfa.fit.pvalue}$. "
        "Also $p$ < \\val{results.measurement_results.P3_cfa.fit.pvalue} and "
        "$p_{\\text{overall}}$ = \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}. "
        "The item about worrying that it will be difficult for me in mathematics classes had an overall $p$-value of "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}, "
        "its uniform p-value is \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_uniform}, "
        "including the item about worrying that it will be difficult for me in mathematics classes at "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}, "
        "the failure-anxiety item had \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}, "
        "and another item (\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}). "
        "The rule requires $p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$ "
        "and the nervous item had an overall p-value of \\val{results.measurement_results.P5_dif.GRP_SEX.items.2.p_overall}."
    )

    # Inactive registry: $p < \val$ and prose p-value shapes stay untouched
    inactive_out, _ = numbers.normalize_tex_units(tex, ents)
    assert "$p < \\val{results.measurement_results.P3_cfa.fit.pvalue}$" in inactive_out

    with _activate(tmp_path):
        out, rec = numbers.normalize_tex_units(tex, ents)
        assert "with $p < .001$." in out
        assert "Also $p < .001$ and $p_{\\text{overall}} < .001$." in out
        assert "had an overall $p$-value below $.001$," in out
        assert "its uniform p-value is below $.001$," in out
        assert "mathematics classes ($p < .001$)," in out
        assert "the failure-anxiety item had $p < .001$," in out
        assert "and another item ($p < .001$)." in out
        # M2: threshold keys are excluded from small_p floor
        assert "$p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$" in out
        # Non-small p (0.0012 -> .001) stays keyed
        assert "\\val{results.measurement_results.P5_dif.GRP_SEX.items.2.p_overall}" in out
        assert rec["p_value_sign"] == 8
        # Zero number_audit unkeyed-decimal or leading-zero issues
        assert number_audit.audit_tex(out) == []


def test_b71_2b_dif_p_threshold_inequality_and_noun_cutoff_exemption(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex = (
        "This study flags an item only when the overall likelihood-ratio test reaches "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}. "
        "An item is flagged if and only if the overall likelihood-ratio test has "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}. "
        "Three items fell below the \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} alpha, "
        "and the test reaches the \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} cutoff."
    )

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 2
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res)
        assert "reaches $p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$." in rep
        assert "has $p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$." in rep
        assert "reaches the \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} cutoff." in rep
        assert rec["by_kind"].get("dif_p_threshold_ineq") == 2
        # Compose with c6 normalize_tex_units
        after_c6, _ = numbers.normalize_tex_units(rep, numbers.inventory(res, dr))
        assert "$p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$" in after_c6
        assert released_facts.claim_number_conflict_findings(after_c6, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_2c_dif_vs_invariance_drop_baseline_and_arithmetic(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex = (
        "The DIF sample is smaller than the invariance sample because the DIF models additionally exclude "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students. "
        "The analysed sample is smaller than the invariance sample because "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_missing_group} students with a missing gender code and "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students with too few observed rest items were excluded."
    )

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 1
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res, data_report=dr)
        assert "The DIF sample is smaller than the invariance sample because the DIF models additionally exclude" in rep
        assert "The analysed sample is smaller than the analytic sample because" in rep
        assert rec["by_kind"].get("dif_vs_invariance_baseline") == 1
        assert released_facts.claim_number_conflict_findings(rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_2d_ctt_item_total_r_n_and_n_used_range_rebinding(tmp_path: Path) -> None:
    res = copy.deepcopy(_demo_results())
    res["measurement_results"]["P1_ctt"]["items"].append(
        {"item": "IT_EXCL", "mean": 2.1, "sd": 0.9, "item_total_r": 0.10, "item_total_r_n": 1200, "n_used": 1200, "in_alpha": False}
    )
    dr = _demo_data_report()
    tex = (
        "Item means include \\val{results.measurement_results.P1_ctt.items.4.mean} for the poor-marks item. "
        "Corrected correlations were computed on between "
        "\\val{results.measurement_results.P1_ctt.items.0.item_total_r_n} for item 1 and "
        "\\val{results.measurement_results.P1_ctt.items.3.item_total_r_n} for item 4 students per item."
    )

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 1
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res)
        # Rebinds items.0 (3460) -> items.4 (3458), ignoring in_alpha=False (1200), and updates item 1 -> item 5
        assert "\\val{results.measurement_results.P1_ctt.items.4.item_total_r_n} for item 5" in rep
        assert "\\val{results.measurement_results.P1_ctt.items.3.item_total_r_n} for item 4" in rep
        assert rec["by_kind"].get("ctt_item_n_range") == 1
        assert released_facts.claim_number_conflict_findings(rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_2e_tables_invariance_delta_precision_alignment(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    # Inactive registry: scalar delta_cfi (1.256e-05) stays 3-dp '.000'
    rec_inactive = tables._build_invariance(res, dr, {"GRP_SEX": "Student Gender"}, "psychometrics")
    assert rec_inactive is not None
    assert rec_inactive["rows"][2][6] == ".000"
    trec_inactive = tables._build_table_record(
        "psy_tab0_invariance", rec_inactive, caption=rec_inactive["caption"]
    )
    tex_inactive = tables.render_table_tex(trec_inactive)
    assert ".000" in tex_inactive and ".00001" not in tex_inactive

    with _activate(tmp_path):
        rec_active = tables._build_invariance(res, dr, {"GRP_SEX": "Student Gender"}, "psychometrics")
        assert rec_active is not None
        assert rec_active["rows"][1][6] == "-.0002"
        assert rec_active["rows"][2][6] == ".00001"
        trec_active = tables._build_table_record(
            "psy_tab0_invariance", rec_active, caption=rec_active["caption"]
        )
        tex_active = tables.render_table_tex(trec_active)
        assert ".00001" in tex_active
        plain_delta_5dp = (
            "\\begin{table}[htbp]\n\\caption{Invariance}\n\\begin{tabular}{lrr}\n"
            "\\toprule\nStep & Delta CFI & Delta RMSEA \\\\\n\\midrule\n"
            "metric & -.0002 & -.015 \\\\\n"
            "scalar & .00001 & -.024 \\\\\n"
            "strict & -.003 & -.001 \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        assert tables.validate_apa_table(plain_delta_5dp) == []
        assert any(
            f["code"] == tables.APA_TABLE_DECIMAL_PRECISION
            for f in tables.validate_apa_table(plain_delta_5dp.replace(".00001", ".0009"))
        )

        res_tiny = copy.deepcopy(res)
        res_tiny["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -1.256e-05
        res_tiny["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 2.1e-07
        rec_tiny = tables._build_invariance(res_tiny, dr, {"GRP_SEX": "Student Gender"}, "psychometrics")
        assert rec_tiny is not None
        assert rec_tiny["rows"][1][6] == ".0000"
        assert rec_tiny["rows"][2][6] == "-.00001"
        trec_tiny = tables._build_table_record(
            "psy_tab0_invariance", rec_tiny, caption=rec_tiny["caption"]
        )
        assert "\\ensuremath{-}.00001" in tables.render_table_tex(trec_tiny)


def test_b71_2f_unqualified_administered_three_frames_and_exemptions(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex = (
        "The student questionnaire administered a six-item Mathematics Anxiety scale to the national sample. "
        "The study addresses three questions about the six-item Mathematics Anxiety scale administered to "
        "United States 15-year-old respondents in the student questionnaire sample. "
        "The data come from a nationally administered survey of 15-year-old students. "
        "The six Mathematics Anxiety items were administered to this sample, and the matrix retains observed rows. "
        "Missingness could arise because items were not administered by design or because a routing rule skipped them. "
        "The same logic applies to items that the survey administers alongside tests, "
        "and \\textcite{ref_a} noted that the six items were administered to the sample."
    )

    assert prose_checks.repair_reader_prose_artifacts(tex, results=res)[0] == tex

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 3
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res, data_report=dr)
        assert "The student questionnaire fielded a six-item Mathematics Anxiety scale in the national sample." in rep
        assert "fielded among United States 15-year-old respondents in the student questionnaire sample." in rep
        assert "nationally administered survey of 15-year-old students." in rep
        assert "The six Mathematics Anxiety items were included in the student questionnaire for this sample" in rep
        assert "items were not administered by design" in rep
        assert "items that the survey administers alongside tests" in rep
        assert "\\textcite{ref_a} noted that the six items were administered to the sample." in rep
        assert rec["by_kind"].get("unqualified_administered") == 3
        assert released_facts.claim_number_conflict_findings(rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_3a_single_survivor_enumerations_backrefs_and_verb_conjugation(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "\\subsection{Gap Analysis}\n\n"
        "Three distinct gaps follow from this review. First, the applied literature treats the scale as given "
        "across all three invariance steps. This study addresses all three by estimating the full set.\n\n"
        "\\subsection{Next Section}\n\n"
        "Four reasons apply to this choice. First, ordinal items have bounded categories. "
        "Second, thresholds vary. Third, tails compress. This section addresses all four by using WLSMV.\n\n"
        "Two considerations distinguish this design. First, weights are absent.\n\n"
        "The present analysis addresses both in the limitations."
    )

    with _activate(tmp_path):
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res)
        assert "One gap follows from this review. The applied literature treats the scale as given across all three invariance steps. This study addresses this gap by estimating the full set." in rep
        assert "Three reasons apply to this choice." in rep
        assert "This section addresses all three by using WLSMV." in rep
        assert "One consideration distinguishes this design. Weights are absent." in rep
        assert "The present analysis addresses this consideration in the limitations." in rep
        assert rec["total_rewrites"] >= 3


def test_b71_3b_dangling_copular_ellipsis_and_antecedent_guards(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    tex = (
        "A general anxiety factor can absorb the common variance across these clusters, "
        "but the within-cluster similarity leaves a residue. "
        "The loadings, all above \\val{results.measurement_results.P3_cfa.loadings.3.est_std}, "
        "and the omega-total of \\val{results.measurement_results.P2_omega.omega_total} suggest it is not.\n\n"
        "Table 3 reports fit. Three indices indicate that fit is close, whereas RMSEA indicates it is not.\n\n"
        "The practical question is whether the bias is severe. The loadings suggest it is not.\n\n"
        "A secondary factor would distort loadings. The loadings suggest it does not."
    )

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)
        confs = released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr, output_dir=str(folder))
        assert len(confs) == 1
        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, str(folder), results=res, data_report=dr)
        assert "suggest that this residual covariance does not undermine single-factor scoring." in rep
        # M4 negative controls preserved verbatim
        assert "Three indices indicate that fit is close, whereas RMSEA indicates it is not." in rep
        assert "The practical question is whether the bias is severe. The loadings suggest it is not." in rep
        assert "A secondary factor would distort loadings. The loadings suggest it does not." in rep
        assert rec["by_kind"].get("dangling_copular_ellipsis") == 1
        _assert_zero_contrast_hits(rep)
        assert released_facts.claim_number_conflict_findings(rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []


def test_b71_3c_generated_battery_vocabulary_rewrites_and_phonetic_articles(tmp_path: Path) -> None:
    tex = (
        "Yet no paper reports a full categorical measurement battery for this scale. "
        "It provides the first full categorical measurement battery in the corpus. "
        "This study provides an ordinal battery and an analytic battery, "
        "while prior categorical measurement batteries omitted DIF. "
        "A prior paper administered a cognitive test battery to students."
    )

    # Inactive registry: generated battery rewrites do not run
    out_inactive, _ = prose_checks.repair_pipeline_vocabulary(tex)
    assert "full categorical measurement battery" in out_inactive

    with _activate(tmp_path):
        out, rec = prose_checks.repair_pipeline_vocabulary(tex)
        assert "no paper reports a full categorical measurement analysis set for this scale." in out
        assert "the first full categorical measurement analysis set in the corpus." in out
        assert "this study provides an ordinal analysis set and a set of analyses," in out.lower()
        assert "analytic analysis" not in out.lower()
        assert "prior categorical measurement analysis sets omitted DIF." in out
        assert "administered a cognitive test battery to students." in out
        # Zero pipeline_vocabulary survivors on non-test-instrument prose
        non_inst = out.replace("administered a cognitive test battery to students.", "")
        assert prose_checks.pipeline_vocabulary_survivors(non_inst, [non_inst]) == []
        assert rec["replaced"] >= 5


def test_b71_3d_journal_format_clustering_sampling_units_and_span(tmp_path: Path) -> None:
    base_doc = (
        "\\documentclass[man]{apa7}\n"
        "\\shorttitle{SHORT RUNNING HEAD}\n"
        "\\title{Full Title}\n"
        "\\abstract{Short abstract text.}\n"
        "\\begin{document}\n"
        "\\section{Introduction}\nWe ask RQ1: does the scale hold?\n"
        "\\section{Literature Review}\nPrior work exists.\n"
        "\\section{Method}\nThe estimation uses unweighted WLSMV. REPLACE_CLUST\n"
        "\\section{Results}\nResults text.\n"
        "\\section{Discussion}\nPractical implications follow.\n"
        "\\printbibliography\n"
        "\\end{document}\n"
    )
    long_id_sent = (
        "The school identifier is present in the host extract, covering 154 schools across the sampled regions, "
        "but it is excluded from the item analysis matrix and is not modeled."
    )
    indep_stud_sent = "The analysis therefore treats students as independent observations in single-level estimation."
    indep_items_false = "The baseline model treats the six items as independent indicators."

    tex_id = base_doc.replace("REPLACE_CLUST", long_id_sent)
    tex_stud = base_doc.replace("REPLACE_CLUST", indep_stud_sent)
    tex_items = base_doc.replace("REPLACE_CLUST", indep_items_false)

    # Inactive registry: JF_METHOD_NO_CLUSTERING still fires on tex_id and tex_stud
    assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(tex_id).codes
    assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(tex_stud).codes

    with _activate(tmp_path):
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(tex_id).codes
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(tex_stud).codes
        # M6: 'treats the six items as independent' must STILL flag JF_METHOD_NO_CLUSTERING
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(tex_items).codes


def test_b71_3e_spec_echo_percentage_mend_and_outcome_rate_exemption(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    spec = {
        "potential_limitations": "Pre-exclusion missingness is roughly 23-24% per item (about 23.5% overall), and 40.0% in train_y.",
        "confidence_level": 99,
    }
    tex = (
        "The data documentation's full-sample figure of roughly 23--24\\% per item describes the extract before exclusion. "
        "Another summary cites a roughly 23\u201324\\% rate and roughly 23--24\\% of records, plus of 23.5\\% per item. "
        "Confidence intervals use 99\\% levels, and the outcome rate is 40.0\\%. "
        "Prior work by \\textcite{ref_b} reported 24\\%."
    )

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr, spec=spec)
        # Write train_y.csv with 40.0% positive rate (2 of 5 rows)
        (folder / "train_y.csv").write_text("y\n1\n1\n0\n0\n0\n", encoding="utf-8")
        (folder / "paper.tex").write_text(tex, encoding="utf-8")
        assert invariants.check_percentage_from_spec_not_run(invariants.RunArtifacts(str(folder))) != []

        confs = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
        )
        assert len(confs) >= 1

        rep, rec = prose_checks.repair_reader_prose_artifacts(
            tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "figure of roughly one quarter of records per item describes" in rep
        assert "a a " not in rep.lower()
        assert "of records of" not in rep.lower()
        assert "Confidence intervals use 99\\% levels, and the outcome rate is 40.0\\%." in rep
        assert "Prior work by \\textcite{ref_b} reported 24\\%." in rep
        assert rec["by_kind"].get("spec_echo_percentage", 0) == 4

        (folder / "paper.tex").write_text(
            rep.replace("99\\%", "95\\%").replace("Prior work by \\textcite{ref_b} reported 24\\%.", ""),
            encoding="utf-8",
        )
        assert invariants.check_percentage_from_spec_not_run(invariants.RunArtifacts(str(folder))) == []
        assert (
            released_facts.claim_number_conflict_findings(
                rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )


def test_b71_commit3_writer_psychometrics_substitutions_and_hygiene() -> None:
    entries = dataset_texts.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]
    assert len(entries) == 4
    for idx in (0, 1):
        val = entries[idx][2]["any"]
        assert "manifest" not in val
        assert "registry" not in val

    joined_23 = entries[2][2]["any"] + "\n" + entries[3][2]["any"]
    bad_braces = [
        m.group(0)
        for m in re.finditer(r"\{([^{}]*)\}", joined_23)
        if m.group(1) not in {"dataset", "sample_n", "waves"}
    ]
    assert bad_braces == []
    hsls_like = re.findall(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", joined_23)
    assert [t for t in hsls_like if t not in {"W1", "W2", "W3", "W4"}] == []
    assert ("4-" + "point") not in joined_23
    assert ("NC" + "ES") not in joined_23
    assert not re.search(r"\bp1[ij]\b", joined_23, re.IGNORECASE)

    joined_norm = re.sub(r"\s+", " ", joined_23)
    # Preserve B69/B70 required substring verbatim
    assert (
        "available_rest_mean requires min_rest_items observed rest items and reconcile "
        "P5_dif.<group>.n with both n_dropped_missing_group and n_dropped_sparse_rest"
    ) in joined_norm
    # Verify new Batch 71 clauses (M6 + S2)
    assert "n_dropped_other_levels" in joined_norm
    assert "P6_invariance.<group>.n_analyzed already excludes n_dropped_missing_group" in joined_norm
    assert "single-group" in joined_norm and "configural" in joined_norm
    assert "item_total_r_n" in joined_norm
    assert "research_spec" in joined_norm or "pre-exclusion" in joined_norm
    assert "battery" in joined_norm


def test_b71_diff_review_r1_dm1_to_dm6_ds1_ds2_dc1(tmp_path: Path) -> None:
    import time

    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr)

        # DM1: escaped \$ inside math mode preserves in_math parity; soft-\n wrap inside item stem
        dm1_tex = (
            "Cost is $\\text{US\\$50}$ per student. "
            "Later, chi-square has $p < \\val{results.measurement_results.P3_cfa.fit.pvalue}$. "
            "Three items had small p-values, including the item about worrying that it\n"
            "will be difficult for me in mathematics classes at "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}."
        )
        dm1_out, dm1_rec = numbers.normalize_tex_units(dm1_tex, ents)
        assert "Later, chi-square has $p < .001$." in dm1_out
        assert "$$p < .001$$" not in dm1_out
        assert "mathematics classes ($p < .001$)." in dm1_out
        assert dm1_rec["p_value_sign"] == 2

        # DM2: soft-\n wraps and >45-char NPs in 'whether/undocumented ... administered' spared; active soft-\n caught
        dm2_tex = (
            "Non-administration routing is possible. "
            "Missingness could arise because whether the six items\n"
            "were administered to this sample is unknown. "
            "It remains undocumented how the six unreversed student survey Mathematics Anxiety items "
            "were administered to this sample. "
            "The student questionnaire administered a six-item\n"
            "Mathematics Anxiety scale to the\nnational sample."
        )
        assert len(released_facts.claim_number_conflict_findings(dm2_tex, ntex, (), res, data_report=dr, output_dir=str(folder))) == 1
        dm2_rep, dm2_rec = prose_checks.repair_reader_prose_artifacts(
            dm2_tex, str(folder), results=res, data_report=dr
        )
        assert "whether the six items\nwere administered to this sample is unknown." in dm2_rep
        assert "It remains undocumented how the six unreversed student survey Mathematics Anxiety items were administered to this sample." in dm2_rep
        assert "The student questionnaire fielded a six-item Mathematics Anxiety scale in the national sample." in dm2_rep
        assert dm2_rec["by_kind"].get("unqualified_administered") == 1
        assert released_facts.claim_number_conflict_findings(dm2_rep, ntex, (), res, data_report=dr, output_dir=str(folder)) == []

        # DM3: plural->singular subject back-reference verb conjugation, soft-\n wrap, & post-sentence announcement
        dm3_tex = (
            "Prior studies treat the scale as established. "
            "Three gaps follow from\nthis review. First, ordinal DIF is untested. "
            "These three gaps motivate the present study, and all three gaps are addressed.\n\n"
            "Two considerations apply here. First, weights are absent.\n\n"
            "Both considerations jointly have consequences for inference."
        )
        dm3_rep, _ = prose_checks.repair_reader_prose_artifacts(dm3_tex, str(folder), results=res)
        assert "One gap follows from\nthis review. Ordinal DIF is untested." in dm3_rep
        assert "This gap motivates the present study, and this gap is addressed." in dm3_rep
        assert "This consideration has consequences for inference." in dm3_rep

        # DM4a/4b/4c/4d: inline % comment safety, 2-group P6_invariance rebind, ', whereas' fit swap, and k_flip == 4
        res_2g = copy.deepcopy(res)
        res_2g["measurement_results"]["P6_invariance"]["GRP_LOC"] = copy.deepcopy(
            res_2g["measurement_results"]["P6_invariance"]["GRP_LOC"]
            if "GRP_LOC" in res_2g["measurement_results"]["P6_invariance"]
            else res_2g["measurement_results"]["P6_invariance"]["GRP_SEX"]
        )
        res_2g["measurement_results"]["P6_invariance"]["GRP_LOC"]["steps"][0]["fit"]["rmsea"] = 0.131
        res_2g["measurement_results"]["P3_cfa_numeric_sensitivity"]["fit_rule"]["rmsea_pass"] = True
        res_2g["measurement_results"]["P3_cfa_numeric_sensitivity"]["fit_rule"]["srmr_pass"] = False
        dr_2g = copy.deepcopy(dr)
        dr_2g["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "GRP_LOC": {"registry_codebook_codes": {"1": "Urban school", "2": "Rural school"}},
        }
        ntex_2g = _write_run_files(folder, res_2g, dr_2g)
        dm4_tex = (
            "The configural factor % inline comment\n"
            "model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} "
            "and RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
            "so exact fit fails, whereas approximate fit passes.\n\n"
            "The configural CFA also fails the study's own RMSEA rule at "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so the scalar invariance "
            "across gender we report rests on a baseline that does not fit acceptably. "
            "Urban and rural school subgroups are examined separately.\n\n"
            "Treating four-category items as continuous changes the fit verdict on three of the four indices."
        )
        dm4_rep, _ = prose_checks.repair_reader_prose_artifacts(
            dm4_tex, str(folder), results=res_2g, data_report=dr_2g
        )
        assert "The single-group ordinal factor model yields CFI" in dm4_rep
        assert "% inline comment model" not in dm4_rep
        assert "so the RMSEA criterion fails, whereas comparative fit passes." in dm4_rep
        assert (
            "The configural CFA also fails the study's own RMSEA rule at "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}"
        ) in dm4_rep
        assert "changes the fit verdict on all four indices." in dm4_rep
        assert "all four of the four" not in dm4_rep
        assert released_facts.claim_number_conflict_findings(dm4_rep, ntex_2g, (), res_2g, data_report=dr_2g, output_dir=str(folder)) == []

        # Restore 1-group run files
        ntex = _write_run_files(folder, res, dr)

        # DM5a & DM5b: descending 'down to' CTT n_used range & double-percent '23% to 24%' / 'between 23% and 24%'
        res_desc = copy.deepcopy(res)
        res_desc["measurement_results"]["P1_ctt"]["items"][0]["n_used"] = 3465
        res_desc["measurement_results"]["P1_ctt"]["items"][1]["n_used"] = 3465
        ntex_desc = _write_run_files(
            folder,
            res_desc,
            dr,
            spec={"potential_limitations": "Missingness was 23% to 24% per item."},
        )
        dm5_tex = (
            "Item counts ranged from \\val{results.measurement_results.P1_ctt.items.0.n_used} "
            "down to \\val{results.measurement_results.P1_ctt.items.1.n_used} students. "
            "Full-sample missingness was 23\\% to 24\\% per item, or between 23\\% and 24\\% per item."
        )
        dm5_rep, _ = prose_checks.repair_reader_prose_artifacts(
            dm5_tex,
            str(folder),
            results=res_desc,
            data_report=dr,
            spec={"potential_limitations": "Missingness was 23% to 24% per item."},
        )
        # Descending preserved: max (items.3 = 3506) down to min (items.4 = 3460)
        assert (
            "from \\val{results.measurement_results.P1_ctt.items.3.n_used} "
            "down to \\val{results.measurement_results.P1_ctt.items.4.n_used}"
        ) in dm5_rep
        assert "roughly one quarter to roughly one quarter" not in dm5_rep
        assert "between roughly one quarter and roughly one quarter" not in dm5_rep
        assert "Full-sample missingness was roughly one quarter of records per item, or roughly one quarter of records per item." in dm5_rep
        assert released_facts.claim_number_conflict_findings(
            dm5_rep,
            ntex_desc,
            (),
            res_desc,
            data_report=dr,
            output_dir=str(folder),
            spec={"potential_limitations": "Missingness was 23% to 24% per item."},
        ) == []

        # DM6: < 0.25s on 30 KB ("x-" * 15000) + " measurement battery", bibliography skip, standalone battery, & in-school hyphen
        t0 = time.perf_counter()
        prose_checks.repair_pipeline_vocabulary(("x-" * 15000) + " measurement battery")
        assert (time.perf_counter() - t0) < 0.25
        dm6_tex = (
            "This study estimates the battery on the national sample and fits an in-school analytic battery.\n"
            "\\begin{thebibliography}{1}\n"
            "\\bibitem{ref_one} Author (2020). A categorical measurement battery. Journal.\n"
            "\\end{thebibliography}"
        )
        dm6_out, dm6_rec = prose_checks.repair_pipeline_vocabulary(dm6_tex)
        assert "This study estimates the set of analyses on the national sample" in dm6_out
        assert "fits an in-school set of analyses." in dm6_out
        assert "Author (2020). A categorical measurement battery. Journal." in dm6_out
        assert dm6_rec["survivors"] == []
        assert prose_checks.pipeline_vocabulary_survivors(dm6_out, []) == []

        # DS1, DS2, & DC1: soft-\n 'is\nnot.', passive 'Observations were treated as independent', & in-math DIF threshold guard
        ds1_tex = (
            "A general anxiety factor absorbs variance, but within-cluster similarity leaves a residue. "
            "The loadings and omega suggest it is\nnot. "
            "In math mode, $p_{\\text{cut}}$ where the overall DIF test has "
            "$\\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} > 0$ is fixed."
        )
        ds1_rep, _ = prose_checks.repair_reader_prose_artifacts(ds1_tex, str(folder), results=res)
        assert "suggest that this residual covariance does not undermine single-factor scoring." in ds1_rep
        assert "$$" not in ds1_rep
        assert "$\\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} > 0$" in ds1_rep

        ds2_doc = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nEstimation is unweighted. Observations were treated as independent.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(ds2_doc).codes


def test_b71_diff_review_round_two_backrefs_paragraphs_spec_clustering_and_deltas(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 2 item one: discourse/subordinate openers, post-nominal PP & relative clauses,
        # plural-only adverb stripping before modals/past verbs, expanded verbs, & intra-sentence pair 'both'
        backref_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "However, these three gaps motivate the present study. "
            "Taken together, these three gaps in the literature leave the scale unvalidated. "
            "Therefore, these three gaps that remain in the literature are jointly addressed here. "
            "Because these three gaps that prior work left open undermine comparisons, "
            "these three gaps together motivated our design.\n\n"
            "Two considerations apply here. First, prior studies test neither metric nor scalar invariance, "
            "whereas this study tests both in a single model.\n\n"
            "Both considerations jointly can bias estimates, so the present analysis addresses both in the limitations."
        )
        br_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_tex, str(folder), results=res)
        assert "However, this gap motivates the present study." in br_rep
        assert "This gap in the literature leaves the scale unvalidated." in br_rep
        assert "Therefore, this gap that remains in the literature is addressed here." in br_rep
        assert "Because this gap that prior work left open undermines comparisons, this gap motivated our design." in br_rep
        assert "whereas this study tests both in a single model." in br_rep
        assert "This consideration can bias estimates, so the present analysis addresses this consideration in the limitations." in br_rep

        # Round 2 item two: paragraph break \n\n never crossed by _P_PROSE_ITEM_AT_GEN or _P_PROSE_VALUE_GEN
        para_p_tex = (
            "We examine the first item\n\n"
            "at \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}. "
            "We also note the overall p-value\n\n"
            "of \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}."
        )
        para_p_out, para_p_rec = numbers.normalize_tex_units(para_p_tex, ents)
        assert para_p_out == para_p_tex
        assert para_p_rec["p_value_sign"] == 0

        # Round 2 item three: 'ranged from 23% to 24%', 'between roughly 23% and 24%', & signed '-23%' guard
        spec_tex = (
            "Pre-exclusion missingness ranged from 23\\% to 24\\% per item. "
            "Item nonresponse was between roughly 23\\% and 24\\% per item. "
            "A signed shift of -23\\% was hypothetical."
        )
        spec_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "ranged from roughly" not in spec_rep
        assert "between roughly one quarter and roughly one quarter" not in spec_rep
        assert "-roughly" not in spec_rep
        assert "Pre-exclusion missingness was roughly one quarter of records per item." in spec_rep
        assert "Item nonresponse was roughly one quarter of records per item." in spec_rep
        assert "A signed shift of -23\\% was hypothetical." in spec_rep
        assert (
            released_facts.claim_number_conflict_findings(
                spec_rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )

        # Round 2 Should item: negated 'did not treat ... as independent observations' & contrastive 'Instead of single-level estimation'
        neg_cl_doc_one = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nUnweighted. We did not treat students as independent observations.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        neg_cl_doc_two = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nUnweighted. Instead of single-level estimation, we wanted multilevel.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        pos_subord_doc = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nBecause no weights are available, the analysis treats students as independent observations.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(neg_cl_doc_one).codes
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(neg_cl_doc_two).codes
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(pos_subord_doc).codes

        # Round 2 Could item: -0.00047 -> -.0005 passes validate_apa_table while -.0006 still fails
        res_47 = copy.deepcopy(res)
        res_47["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.00047
        tab_47 = tables._build_invariance(res_47, dr, {"GRP_SEX": "Gender"}, "psychometrics")
        assert tab_47 is not None
        assert tab_47["rows"][2][6] == "-.0005"
        plain_delta_0005 = (
            "\\begin{table}[htbp]\n\\caption{Invariance}\n\\begin{tabular}{lrr}\n"
            "\\toprule\nStep & Delta CFI & Delta RMSEA \\\\\n\\midrule\n"
            "metric & -.0002 & -.015 \\\\\n"
            "scalar & -.0005 & -.024 \\\\\n"
            "strict & -.003 & -.001 \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        assert tables.validate_apa_table(plain_delta_0005) == []
        assert any(
            f["code"] == tables.APA_TABLE_DECIMAL_PRECISION
            for f in tables.validate_apa_table(plain_delta_0005.replace("-.0005", "-.0006"))
        )


def test_b71_diff_review_round_three_soft_wraps_determiners_spec_and_clustering(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 3 item one: soft-\n & % comments in clause_pre, determiners (both/all/together with),
        # transitive/passive subject relatives, and 3-NP compound subjects
        backref_r3_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested.\n"
            "Because prior studies rely on sum\nscores, these three gaps motivate the present study.\n"
            "Prior studies rely on sum scores\nin national samples, and these three gaps remain open.\n"
            "We fit ordinal models here\nbecause these three gaps warrant attention. % inline note\n"
            "These three gaps motivate our sensitivity checks. "
            "These three gaps undermine both of these conclusions and affect both boys and girls. "
            "Despite these three gaps all of the loadings exceed .80, and we examine these three gaps together with missingness. "
            "These three gaps that motivate prior debates remain unresolved. "
            "These three gaps that were identified in this review motivate our analysis. "
            "Measurement error, sampling noise, and these three gaps undermine comparisons."
        )
        br3_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r3_tex, str(folder), results=res)
        assert "Because prior studies rely on sum\nscores, this gap motivates the present study." in br3_rep
        assert "in national samples, and this gap remains open." in br3_rep
        assert "because this gap warrants attention. % inline note\nThis gap motivates our sensitivity checks." in br3_rep
        assert "This gap undermines both of these conclusions and affects both boys and girls." in br3_rep
        assert "Despite this gap all of the loadings exceed .80, and we examine this gap together with missingness." in br3_rep
        assert "This gap that motivates prior debates remains unresolved." in br3_rep
        assert "This gap that was identified in this review motivates our analysis." in br3_rep
        assert "Measurement error, sampling noise, and this gap undermine comparisons." in br3_rep

        # Round 3 item two: plural 'rates ranged', 'range', 'can range', 'had ranged', 'as ranging', & LaTeX math minus
        spec_r3_tex = (
            "Item missingness rates ranged from 23\\% to 24\\% per item. "
            "Across forms, item nonresponse rates range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness can range from 23\\% to 24\\% per item and had ranged from 23\\% to 24\\% per item. "
            "Nonresponse was reported as ranging from 23\\% to 24\\% per item. "
            "A shift of $-$23\\% was hypothetical, and \\ensuremath{-}23\\% was too."
        )
        spec_r3_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r3_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "Item missingness rates were roughly one quarter of records per item." in spec_r3_rep
        assert "Across forms, item nonresponse rates are roughly one quarter of records per item." in spec_r3_rep
        assert "Pre-exclusion missingness can be roughly one quarter of records per item and had been roughly one quarter of records per item." in spec_r3_rep
        assert "Nonresponse was reported as roughly one quarter of records per item." in spec_r3_rep
        assert "A shift of $-$23\\% was hypothetical, and \\ensuremath{-}23\\% was too." in spec_r3_rep
        assert (
            released_facts.claim_number_conflict_findings(
                spec_r3_rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )

        # Round 3 Should item: negated passive 'Students were not treated as independent' & 'With no weights..., single-level estimation'
        neg_pass_doc = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nUnweighted. Students were not treated as independent.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        pos_with_doc = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nWith no weights in the extract, single-level estimation is used.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(neg_pass_doc).codes
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(pos_with_doc).codes

        # Round 3 Could item: internal \n\n inside _P_PROSE_VALUE_GEN & _P_PROSE_PAREN_GEN never crossed
        internal_nn_tex = (
            "We examine an overall\n\n"
            "p\n\nvalue of \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}. "
            "Paren (\n\n\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall})."
        )
        nn_out, nn_rec = numbers.normalize_tex_units(internal_nn_tex, ents)
        assert nn_out == internal_nn_tex
        assert nn_rec["p_value_sign"] == 0
        split_mod_tex = (
            "We examine an overall\n\n"
            "p-value of \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}."
        )
        sm_out, sm_rec = numbers.normalize_tex_units(split_mod_tex, ents)
        assert sm_out == "We examine an overall\n\np-value below $.001$."
        assert sm_rec["p_value_sign"] == 1


def test_b71_diff_review_round_four_coord_vp_serial_np_math_spec_and_clustering(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 4 item one: coord_vp guards (do not, have + participle, noun/adj homographs),
        # serial NP vs finite clauses, and bare_one_re 'all three together with'
        backref_r4_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps do not explain the discrepancy or justify the shortcut. "
            "These three gaps have persisted and become central to the debate. "
            "These three gaps distort the factor variance and mean. "
            "These three gaps produce measurement error and bias in group comparisons. "
            "These three gaps concern the factor dimensionality and structure of the scale. "
            "These three gaps involve item phrasing and stem wording. "
            "These three gaps affect broad and narrow constructs and distinguish past and present studies. "
            "In this extract, weights are absent, and these three gaps motivate our study. "
            "Because weights fail, clusters vary, and these three gaps motivate our sensitivity checks. "
            "In the existing applied literature, measurement error, sampling noise, and these three gaps undermine comparisons. "
            "This study addresses all three together with missingness."
        )
        br4_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r4_tex, str(folder), results=res)
        assert "This gap does not explain the discrepancy or justify the shortcut." in br4_rep
        assert "This gap has persisted and become central to the debate." in br4_rep
        assert "This gap distorts the factor variance and mean." in br4_rep
        assert "This gap produces measurement error and bias in group comparisons." in br4_rep
        assert "This gap concerns the factor dimensionality and structure of the scale." in br4_rep
        assert "This gap involves item phrasing and stem wording." in br4_rep
        assert "This gap affects broad and narrow constructs and distinguishes past and present studies." in br4_rep
        assert "In this extract, weights are absent, and this gap motivates our study." in br4_rep
        assert "Because weights fail, clusters vary, and this gap motivates our sensitivity checks." in br4_rep
        assert "In the existing applied literature, measurement error, sampling noise, and this gap undermine comparisons." in br4_rep
        assert "This study addresses this gap together with missingness." in br4_rep

        # Round 4 item two: inline math '$23\%$--$24\%$' / '$\approx 24\%$', do/did/cannot/had not, VP 'and ranged', & post-nominal 'between'
        spec_r4_tex = (
            "Missingness was $23\\%$--$24\\%$ per item, or $\\approx 24\\%$ per item. "
            "Pre-exclusion missingness did range from 23\\% to 24\\% per item, "
            "did not range from 23\\% to 24\\% per item, "
            "cannot range from 23\\% to 24\\% per item, "
            "and had not ranged from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness exceeded the cutoff and ranged from 23\\% to 24\\% per item. "
            "Item missingness between 23\\% and 24\\% per item was noted in the specification."
        )
        spec_r4_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r4_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "$roughly" not in spec_r4_rep and "\\approx roughly" not in spec_r4_rep
        assert "Missingness was roughly one quarter of records per item, or roughly one quarter of records per item." in spec_r4_rep
        assert "Pre-exclusion missingness was roughly one quarter of records per item" in spec_r4_rep
        assert "was not roughly one quarter of records per item" in spec_r4_rep
        assert "cannot be roughly one quarter of records per item" in spec_r4_rep
        assert "and had not been roughly one quarter of records per item." in spec_r4_rep
        assert "Pre-exclusion missingness exceeded the cutoff and was roughly one quarter of records per item." in spec_r4_rep
        assert "Item missingness of roughly one quarter of records per item was noted in the specification." in spec_r4_rep
        assert len(re.findall(r"(?<!\\)\$", spec_r4_rep)) % 2 == 0
        assert (
            released_facts.claim_number_conflict_findings(
                spec_r4_rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )

        # Round 4 Should item: ', which' relative and serial comma negation/contrast preserved in journal_format
        for bad_method in (
            "Unweighted. Unlike prior studies, which used single-level estimation, we stopped early.",
            "Unweighted. We did not treat classrooms, schools, or students as independent observations.",
            "Unweighted. Instead of ad hoc adjustments, naive pooling, or single-level estimation, multilevel was planned.",
        ):
            doc_bad = (
                "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
                "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
                f"\\section{{Method}}\n{bad_method}\n"
                "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
            )
            assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(doc_bad).codes

        doc_good = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nNo weights are available, and single-level estimation is used.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(doc_good).codes

        # Round 4 Could item: cross-paragraph copular antecedent spares paragraph-initial 'suggest it is not.'
        cross_para_ell = (
            "A central question is whether this residual correlation is large enough to distort scoring.\n\n"
            "The loadings and omega suggest it is not."
        )
        ell_rep, ell_rec = prose_checks.repair_reader_prose_artifacts(cross_para_ell, str(folder), results=res)
        assert ell_rep == cross_para_ell
        assert ell_rec["by_kind"].get("dangling_copular_ellipsis", 0) == 0


def test_b71_diff_review_round_five_have_perf_inf_to_math_sub_coord_do_and_clustering(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 5 item one: have + participle vs coordinated finite verbs, prepositional 'to' vs infinitive 'to', and 'help'
        backref_r5_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps have been noted in prior work and remain unresolved. "
            "These three gaps have persisted in prior work and motivate our study. "
            "These three gaps have often persisted and become central to the debate. "
            "These three gaps have grown in importance and become central to the debate. "
            "These three gaps apply to this scale and motivate our study. "
            "These three gaps point to local dependence and motivate sensitivity checks. "
            "These three gaps lead to bias and undermine inference. "
            "These three gaps require researchers to model DIF and test invariance. "
            "These three gaps help researchers evaluate items and guide scoring."
        )
        br5_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r5_tex, str(folder), results=res)
        assert "This gap has been noted in prior work and remains unresolved." in br5_rep
        assert "This gap has persisted in prior work and motivates our study." in br5_rep
        assert "This gap has often persisted and become central to the debate." in br5_rep
        assert "This gap has grown in importance and become central to the debate." in br5_rep
        assert "This gap applies to this scale and motivates our study." in br5_rep
        assert "This gap points to local dependence and motivates sensitivity checks." in br5_rep
        assert "This gap leads to bias and undermines inference." in br5_rep
        assert "This gap requires researchers to model DIF and test invariance." in br5_rep
        assert "This gap helps researchers evaluate items." not in br5_rep  # bare 'help' + infinitive keeps 'guide' unconjugated
        assert "This gap helps researchers evaluate items and guide scoring." in br5_rep

        # Round 5 item two: math subtraction spared & coordinated modal/to/do + inverted 'did <NP> range'
        spec_r5_tex = (
            "Difference was $25\\% - 24\\%$ per item, and we computed $10\\% - 24\\%$ across groups. "
            "Pre-exclusion missingness can exceed the cutoff and range from 23\\% to 24\\% per item. "
            "Missingness tends to cluster in late items and range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness did not exceed the cutoff or range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness does not cluster by school or range from 23\\% to 24\\% per item. "
            "Rarely did pre-exclusion missingness range from 23\\% to 24\\% per item."
        )
        spec_r5_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r5_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "Difference was $25\\% - 24\\%$ per item, and we computed $10\\% - 24\\%$ across groups." in spec_r5_rep
        assert "Pre-exclusion missingness can exceed the cutoff and be roughly one quarter of records per item." in spec_r5_rep
        assert "Missingness tends to cluster in late items and be roughly one quarter of records per item." in spec_r5_rep
        assert "Pre-exclusion missingness did not exceed the cutoff and was not roughly one quarter of records per item." in spec_r5_rep
        assert "Pre-exclusion missingness does not cluster by school and is not roughly one quarter of records per item." in spec_r5_rep
        assert "Rarely was pre-exclusion missingness roughly one quarter of records per item." in spec_r5_rep
        _assert_zero_contrast_hits(spec_r5_rep)

        # Round 5 Should item: determiner-led serial NPs and hypothetical 'If ..., ' preserved in journal_format
        for bad_m5 in (
            "Unweighted. We did not treat the classrooms, the schools, or students as independent observations.",
            "Unweighted. We avoided naive pooling, ad hoc adjustments, and the single-level estimation used in prior work.",
            "Unweighted. Unlike prior studies, the earlier literature, or single-level estimation, multilevel was planned.",
            "Unweighted. If schools are ignored, single-level estimation understates standard errors.",
            "Unweighted. If schools are ignored, single-level estimation shifts parameter intervals.",
        ):
            doc_b5 = (
                "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
                "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
                f"\\section{{Method}}\n{bad_m5}\n"
                "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
            )
            assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(doc_b5).codes

        # Round 5 Could item: passive paragraph 1 or \section boundary does NOT suppress paragraph-initial orphaned ellipsis
        for orphan_ell in (
            "The ordinal CFA was estimated with WLSMV.\n\nThe residual loadings and omega suggest it is not.",
            "Every loading is above .80.\n\n\\section{Discussion}\n\nThe residual loadings and omega suggest it is not.",
        ):
            oe_rep, oe_rec = prose_checks.repair_reader_prose_artifacts(orphan_ell, str(folder), results=res)
            assert "suggest that this residual covariance does not undermine single-factor scoring." in oe_rep
            assert oe_rec["by_kind"].get("dangling_copular_ellipsis") == 1


def test_b71_diff_review_round_six_tend_inf_verbs_math_minus_prep_to_and_section_reset(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 6 item one: 'tend' & prep_to_verbs in pl_subj_verbs, -ment/-ure/-ance/-tion infinitives, noun/adj+'to' idioms, -wn participles
        backref_r6_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps tend to bias estimates and distort fit. "
            "These three gaps relate to ordinal scoring and motivate our study. "
            "These three gaps contribute to misfit and undermine inference. "
            "These three gaps require researchers to document missingness and justify exclusions. "
            "These three gaps require researchers to ensure invariance and confirm model fit. "
            "These three gaps require researchers to measure anxiety and explain group differences. "
            "These three gaps serve to obscure DIF and distort group comparisons. "
            "These three gaps appear to capture noise and distort group comparisons. "
            "These three gaps lead analysts to question invariance and restrict comparisons. "
            "These three gaps need to advance theory and guide practice. "
            "These three gaps give rise to bias and undermine inference. "
            "These three gaps matter to practice and motivate our study. "
            "These three gaps have drawn attention and become central to the debate."
        )
        br6_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r6_tex, str(folder), results=res)
        assert "This gap tends to bias estimates and distort fit." in br6_rep
        assert "This gap relates to ordinal scoring and motivates our study." in br6_rep
        assert "This gap contributes to misfit and undermines inference." in br6_rep
        assert "This gap requires researchers to document missingness and justify exclusions." in br6_rep
        assert "This gap requires researchers to ensure invariance and confirm model fit." in br6_rep
        assert "This gap requires researchers to measure anxiety and explain group differences." in br6_rep
        assert "This gap serves to obscure DIF and distort group comparisons." in br6_rep
        assert "This gap appears to capture noise and distort group comparisons." in br6_rep
        assert "This gap leads analysts to question invariance and restrict comparisons." in br6_rep
        assert "This gap needs to advance theory and guide practice." in br6_rep
        assert "This gap gives rise to bias and undermines inference." in br6_rep
        assert "This gap matters to practice and motivates our study." in br6_rep
        assert "This gap has drawn attention and become central to the debate." in br6_rep

        # Round 6 item two: binary LaTeX '$-$' / '$\u2212$' & 'Approximately $10\% - 24\%$' spared; prepositional 'to <NP>' not treated as infinitival 'to'
        u_minus = chr(0x2212)
        spec_r6_tex = (
            f"Difference was 25\\% $-$ 24\\% per item, 10\\% $-$ 24\\% per item, and 10\\% ${u_minus}$ 24\\% per item. "
            "Approximately $10\\% - 24\\%$ was subtracted. "
            "Item missingness rates apply to all forms and range from 23\\% to 24\\% per item. "
            "Item missingness rates are similar to prior waves and range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness did not lead to bias or range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness does not apply to all forms or range from 23\\% to 24\\% per item."
        )
        spec_r6_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r6_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (
            f"Difference was 25\\% $-$ 24\\% per item, 10\\% $-$ 24\\% per item, and 10\\% ${u_minus}$ 24\\% per item."
            in spec_r6_rep
        )
        assert "Approximately $10\\% - 24\\%$ was subtracted." in spec_r6_rep
        assert "Item missingness rates apply to all forms and are roughly one quarter of records per item." in spec_r6_rep
        assert "Item missingness rates are similar to prior waves and are roughly one quarter of records per item." in spec_r6_rep
        assert "Pre-exclusion missingness did not lead to bias and was not roughly one quarter of records per item." in spec_r6_rep
        assert "Pre-exclusion missingness does not apply to all forms and is not roughly one quarter of records per item." in spec_r6_rep
        _assert_zero_contrast_hits(spec_r6_rep)

        # Round 6 Should item: conditional/hypothetical 'If / Unless / Whether ..., <clause>' and 'is biased' in journal_format
        for bad_m6 in (
            "Unweighted. If schools are ignored, single-level estimation is biased.",
            "Unweighted. If nesting is ignored, students are treated as independent by naive models.",
            "Unweighted. Unless hierarchy is absent, single-level estimation is misspecified.",
            "Unweighted. Whether schools vary, single-level estimation is questionable.",
            "Unweighted. Single-level estimation is biased here.",
        ):
            doc_b6 = (
                "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
                "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
                f"\\section{{Method}}\n{bad_m6}\n"
                "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
            )
            assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(doc_b6).codes

        # Round 6 Could item: \section / \subsection inside masked pm separator resets whether-antecedent
        for sec_ell in (
            "A central question is whether the bias is severe.\n\n\\section{Discussion}\n\nThe residual loadings and omega suggest it is not.",
            "Is the bias severe?\n\n\\subsection{Factor Loadings}\nThe residual loadings and omega suggest it is not.",
        ):
            se_rep, se_rec = prose_checks.repair_reader_prose_artifacts(sec_ell, str(folder), results=res)
            assert "suggest that this residual covariance does not undermine single-factor scoring." in se_rep
            assert se_rec["by_kind"].get("dangling_copular_ellipsis") == 1


def test_b71_diff_review_round_seven_adverbs_acronyms_math_ops_two_sent_clustering_and_env_reset(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 7 item one: pre-verbal adverbs, -ly + prep 'to', acronyms 'to DIF', and -ss / manifest / drift infinitives
        backref_r7_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps often motivate sensitivity checks. "
            "These three gaps typically lead to bias and undermine inference. "
            "These three gaps never arise in single-group CFA. "
            "These three gaps only apply to ordinal items. "
            "These three gaps largely reflect routing and motivate our design. "
            "These three gaps contribute substantially to bias and undermine inference. "
            "These three gaps apply broadly to practice and motivate our study. "
            "These three gaps remain open with respect to gender and motivate our study. "
            "These three gaps persist in addition to bias and undermine inference. "
            "These three gaps are central to practice and motivate our study. "
            "These three gaps are unique to DIF and motivate our study. "
            "These three gaps tend to compress item thresholds and distort loadings. "
            "These three gaps lead analysts to dismiss local misfit and restrict comparisons. "
            "These three gaps require researchers to reassess fit and justify exclusions. "
            "These three gaps tend to bypass invariance checks and undermine inference. "
            "These three gaps tend to manifest bias and distort fit. "
            "These three gaps lead item thresholds to drift across groups and distort comparisons."
        )
        br7_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r7_tex, str(folder), results=res)
        assert "This gap often motivates sensitivity checks." in br7_rep
        assert "This gap typically leads to bias and undermines inference." in br7_rep
        assert "This gap never arises in single-group CFA." in br7_rep
        assert "This gap only applies to ordinal items." in br7_rep
        assert "This gap largely reflects routing and motivates our design." in br7_rep
        assert "This gap contributes substantially to bias and undermines inference." in br7_rep
        assert "This gap applies broadly to practice and motivates our study." in br7_rep
        assert "This gap remains open with respect to gender and motivates our study." in br7_rep
        assert "This gap persists in addition to bias and undermines inference." in br7_rep
        assert "This gap is central to practice and motivates our study." in br7_rep
        assert "This gap is unique to DIF and motivates our study." in br7_rep
        assert "This gap tends to compress item thresholds and distort loadings." in br7_rep
        assert "This gap leads analysts to dismiss local misfit and restrict comparisons." in br7_rep
        assert "This gap requires researchers to reassess fit and justify exclusions." in br7_rep
        assert "This gap tends to bypass invariance checks and undermine inference." in br7_rep
        assert "This gap tends to manifest bias and distort fit." in br7_rep
        assert "This gap leads item thresholds to drift across groups and distort comparisons." in br7_rep

        # Round 7 item two: binary '$24\%$ $-$ $23\%$', '\ensuremath{-}', '+', & 'lead directly to bias' / 'allow analysts to check'
        spec_r7_tex = (
            "The gap was $24\\%$ $-$ $23\\%$ per item, and $24\\%$ $-$ $10\\%$ per item. "
            "Difference was 24\\% \\ensuremath{-} 10\\% per item, and $24\\%$ + $1\\%$ per item. "
            "Item missingness rates lead directly to bias and range from 23\\% to 24\\% per item. "
            "Pre-exclusion missingness did not lead directly to bias or range from 23\\% to 24\\% per item. "
            "Missingness rates allow analysts to check routing and range from 23\\% to 24\\% per item."
        )
        spec_r7_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r7_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "The gap was $24\\%$ $-$ $23\\%$ per item, and $24\\%$ $-$ $10\\%$ per item." in spec_r7_rep
        assert "Difference was 24\\% \\ensuremath{-} 10\\% per item, and $24\\%$ + $1\\%$ per item." in spec_r7_rep
        assert "Item missingness rates lead directly to bias and are roughly one quarter of records per item." in spec_r7_rep
        assert "Pre-exclusion missingness did not lead directly to bias and was not roughly one quarter of records per item." in spec_r7_rep
        assert "Missingness rates allow analysts to check routing and are roughly one quarter of records per item." in spec_r7_rep
        _assert_zero_contrast_hits(spec_r7_rep)

        # Round 7 Should item: two-sentence Method with negated weights sentence + coordinated 'If A, and single-level..., B'
        for good_m7 in (
            "Survey weights were not used. With no weights in the extract, single-level estimation is used.",
            "Sampling weights are not available in this extract. Because school identifiers are unlinked, the analysis treats students as independent observations.",
            "No sampling weights are provided in the file. In this study, single-level estimation is used.",
            "Weights were not modeled. Given this design, students were treated as independent.",
        ):
            doc_g7 = (
                "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
                "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
                f"\\section{{Method}}\n{good_m7}\n"
                "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
            )
            assert "JF_METHOD_NO_CLUSTERING" not in journal_format.check_journal_format(doc_g7).codes

        doc_coord_if = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nUnweighted. If schools are ignored, and single-level estimation is used, standard errors are understated.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(doc_coord_if).codes

        # Round 7 Could item: \begin{appendix} and float \begin{table}[htbp]...\end{table} reset cross-paragraph whether-antecedent
        for env_ell in (
            "A central question is whether the bias is severe.\n\n\\begin{appendix}\n\nThe residual loadings and omega suggest it is not.",
            "\\begin{table}[htbp]\n\\caption{Test of whether the bias is severe.}\n\\end{table}\n\nThe residual loadings and omega suggest it is not.",
        ):
            ee_rep, ee_rec = prose_checks.repair_reader_prose_artifacts(env_ell, str(folder), results=res)
            assert "suggest that this residual covariance does not undermine single-factor scoring." in ee_rep
            assert ee_rec["by_kind"].get("dangling_copular_ellipsis") == 1


def test_b71_diff_review_round_eight_comma_which_unspaced_math_sub_and_vocab_skip_spans(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 8 item one: non-restrictive ', which ...,' relative clauses in subj_rel_re & obj_rel_re
        backref_r8_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps, which remain open in the literature, motivate our study. "
            "These three gaps, which typically remain open, often motivate our study and rarely warrant shortcuts. "
            "These three gaps, which prior studies left open, motivate our study. "
            "These three gaps, which were noted in prior work, remain unresolved. "
            "This study addresses these three gaps, which remain open in the literature. "
            "These three gaps which remain open, motivate our study."
        )
        br8_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r8_tex, str(folder), results=res)
        assert "This gap, which remains open in the literature, motivates our study." in br8_rep
        assert "This gap, which typically remains open, often motivates our study and rarely warrants shortcuts." in br8_rep
        assert "This gap, which prior studies left open, motivates our study." in br8_rep
        assert "This gap, which was noted in prior work, remains unresolved." in br8_rep
        assert "This study addresses this gap, which remains open in the literature." in br8_rep
        assert "This gap which remains open, motivates our study." in br8_rep

        # Round 8 item two: unspaced / half-spaced inline-math subtraction '$24\%$-$10\%$' & '$25\%$-$24\%$' spared while '$23\%$--$24\%$' mends
        spec_r8_tex = (
            "Difference was $24\\%$-$10\\%$ per item, $25\\%$-$24\\%$ per item, $24\\%$- $10\\%$ per item, and $24\\%$ -$10\\%$ per item. "
            "Missingness was $23\\%$--$24\\%$ per item."
        )
        spec_r8_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r8_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (
            "Difference was $24\\%$-$10\\%$ per item, $25\\%$-$24\\%$ per item, $24\\%$- $10\\%$ per item, and $24\\%$ -$10\\%$ per item."
            in spec_r8_rep
        )
        assert "Missingness was roughly one quarter of records per item." in spec_r8_rep
        assert len(re.findall(r"(?<!\\)\$", spec_r8_rep)) % 2 == 0

        # Round 8 Should item: 'An ordinal measurement battery' -> 'A set...' & skip \begin{thebibliography} + \textcite{...-registry-...}
        vocab_r8_tex = (
            "An ordinal measurement battery was planned, and prior work \\textcite{smith-registry-2020} tested this.\n"
            "\\begin{thebibliography}{1}\n"
            "\\bibitem{smith-registry-2020} Smith (2020). An ordinal measurement battery in the national registry.\n"
            "\\end{thebibliography}\n"
        )
        vocab_r8_rep, vocab_r8_rec = prose_checks.repair_pipeline_vocabulary(vocab_r8_tex)
        assert "A set of ordinal measurement analyses was planned, and prior work \\textcite{smith-registry-2020} tested this." in vocab_r8_rep
        assert "\\bibitem{smith-registry-2020} Smith (2020). An ordinal measurement battery in the national registry." in vocab_r8_rep
        assert vocab_r8_rec["survivors"] == []


def test_b71_diff_review_round_nine_rel_adverbs_comma_balance_val_arith_and_cite_brackets(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 9 item one: pre-participle adverbs & comma balance in subj_rel_re/obj_rel_re + modal/past relative verbs
        backref_r9_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps, which are often ignored in applied work, motivate our study. "
            "These three gaps, which were recently identified in the literature, motivate our study. "
            "These three gaps, which have largely remained untested, motivate our study. "
            "These three gaps, which remain poorly documented in prior studies, motivate our study. "
            "These three gaps that are often ignored in applied work motivate our study. "
            "These three gaps, which prior studies have often overlooked, motivate our study. "
            "These three gaps, which persisted in prior work, motivate our study. "
            "These three gaps, which can bias group comparisons, motivate our study."
        )
        br9_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r9_tex, str(folder), results=res)
        assert "This gap, which is often ignored in applied work, motivates our study." in br9_rep
        assert "This gap, which was recently identified in the literature, motivates our study." in br9_rep
        assert "This gap, which has largely remained untested, motivates our study." in br9_rep
        assert "This gap, which remains poorly documented in prior studies, motivates our study." in br9_rep
        assert "This gap that is often ignored in applied work motivates our study." in br9_rep
        assert "This gap, which prior studies have often overlooked, motivates our study." in br9_rep
        assert "This gap, which persisted in prior work, motivates our study." in br9_rep
        assert "This gap, which can bias group comparisons, motivates our study." in br9_rep

        # Round 9 item two: binary arithmetic between spec-echoed percentage and \val{...} macro spared
        spec_r9_tex = (
            "Difference was $24\\%$ - \\val{data_report.missingness_summary.IT_A.pct_missing}. "
            "Difference was 24\\% - \\val{data_report.missingness_summary.IT_A.pct_missing}. "
            "Difference was \\val{data_report.missingness_summary.IT_A.pct_missing} - 24\\%. "
            "Difference was \\val{data_report.missingness_summary.IT_A.pct_missing} - $24\\%$. "
            "Total was $24\\%$ + \\val{data_report.missingness_summary.IT_A.pct_missing}."
        )
        spec_r9_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r9_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert spec_r9_rep == spec_r9_tex

        # Round 9 Should item: tabular skipped in _visible_prose, and \parencite[p.~5] / [e.g.,][p.~12] / \parencite* masked cleanly
        vocab_tab_tex = (
            "Prior work \\parencite[e.g.,][p.~12]{smith-registry-2020} and \\parencite*{jones-locked-2021} tested this.\n"
            "\\begin{tabular}{ll}\n"
            "ordinal measurement battery & locked\\\\\n"
            "\\end{tabular}\n"
        )
        vt_rep, vt_rec = prose_checks.repair_pipeline_vocabulary(vocab_tab_tex)
        assert vt_rep == vocab_tab_tex
        assert vt_rec["survivors"] == []

        cite_page_tex = (
            "Prior work \\parencite[p.~5]{smith2020} reported roughly 23--24\\% per item. "
            "Prior work \\parencite[see App.]{smith2020.rev} reported roughly 23--24\\% per item. "
            "Earlier authors \\parencite[p.~5]{smith2020} noted that the six items were administered to the sample."
        )
        cp_rep, _ = prose_checks.repair_reader_prose_artifacts(
            cite_page_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert cp_rep == cite_page_tex


def test_b71_diff_review_round_ten_rmod_gate_capital_multicite_and_pm_dollar_trim(tmp_path: Path) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 10 item one: (?(rmod_v)...) gates rmod_inf so are/were + present/bound/common and do/did/had work cleanly
        backref_r10_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps, which are present in prior work, motivate our study. "
            "These three gaps, which are often present in survey data, motivate our study. "
            "These three gaps, which are not bound by sample size, motivate our study. "
            "These three gaps, which are common in survey data, motivate our study. "
            "These three gaps, which do not apply to this scale, motivate our study. "
            "These three gaps, which do not remain open in this sample, motivate our study. "
            "These three gaps, which did not arise in single-group models, motivate our study. "
            "These three gaps, which had remained untested, motivate our study. "
            "These three gaps that are present in prior work motivate our study. "
            "These three gaps that do not apply to this scale motivate our study."
        )
        br10_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r10_tex, str(folder), results=res)
        assert "This gap, which is present in prior work, motivates our study." in br10_rep
        assert "This gap, which is often present in survey data, motivates our study." in br10_rep
        assert "This gap, which is not bound by sample size, motivates our study." in br10_rep
        assert "This gap, which is common in survey data, motivates our study." in br10_rep
        assert "This gap, which does not apply to this scale, motivates our study." in br10_rep
        assert "This gap, which does not remain open in this sample, motivates our study." in br10_rep
        assert "This gap, which did not arise in single-group models, motivates our study." in br10_rep
        assert "This gap, which had remained untested, motivates our study." in br10_rep
        assert "This gap that is present in prior work motivates our study." in br10_rep
        assert "This gap that does not apply to this scale motivates our study." in br10_rep

        # Round 10 Should item: capitalized \Textcite / \Parencite and multi-cite \parencites
        vocab_r10_tex = (
            "\\Textcite{smith-registry-2020} and \\Parencite[p.~5]{jones-locked-2021} tested this, "
            "while \\parencites[p.~5]{smith-registry-2020}[p.~9]{jones-registry-2021}[p.~12]{doe-locked-2022} confirmed it."
        )
        vr10_rep, vr10_rec = prose_checks.repair_pipeline_vocabulary(vocab_r10_tex)
        assert vr10_rep == vocab_r10_tex
        assert vr10_rec["survivors"] == []

        cite_cap_tex = (
            "\\Textcite{smith2020} reported roughly 23--24\\% per item. "
            "\\Textcite[p.~5]{smith2020} noted that the six items were administered to the sample."
        )
        cc_rep, _ = prose_checks.repair_reader_prose_artifacts(
            cite_cap_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert cc_rep == cite_cap_tex

        # Round 10 Could item: '$\pm$' spared & trailing '$' before unrelated '$\approx$' trimmed so spec-echo mends
        spec_r10_tex = (
            "Estimate was $24\\%$ $\\pm$ $2\\%$ across schools, and \\val{data_report.missingness_summary.IT_A.pct_missing} $\\pm$ $24\\%$. "
            "Missingness was roughly 23--24\\% $\\approx$ one quarter of the cohort."
        )
        spec_r10_rep, _ = prose_checks.repair_reader_prose_artifacts(
            spec_r10_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (
            "Estimate was $24\\%$ $\\pm$ $2\\%$ across schools, and \\val{data_report.missingness_summary.IT_A.pct_missing} $\\pm$ $24\\%$."
            in spec_r10_rep
        )
        assert "Missingness was roughly one quarter $\\approx$ one quarter of the cohort." in spec_r10_rep
        assert len(re.findall(r"(?<!\\)\$", spec_r10_rep)) % 2 == 0


def test_b71_diff_review_round_eleven_obj_rel_homographs_cite_caps_cfg_split_and_bisect(tmp_path: Path) -> None:
    import time

    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 11 item one: restrictive object-rel adjective homographs, transitive/perfect rel_obj_np, and lexical do/did [not] have
        backref_r11_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps that present studies ignored motivate our study. "
            "These three gaps that narrow scales omitted motivate our study. "
            "This study addresses these three gaps that present studies ignored. "
            "These three gaps, which bias factor loadings, motivate our study. "
            "These three gaps, which undermine scalar invariance, motivate our study. "
            "These three gaps, which pose a problem, motivate our study. "
            "These three gaps, which have often overlooked ordinal thresholds, motivate our study. "
            "These three gaps, which have biased factor loadings, motivate our study. "
            "These three gaps, which limited parameter recovery, motivate our study. "
            "These three gaps, which had undermined scalar invariance, motivate our study. "
            "These three gaps, which do not have empirical support, motivate our study. "
            "These three gaps, which did not have sufficient power, motivate our study. "
            "These three gaps, which do have practical consequences, motivate our study."
        )
        br11_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r11_tex, str(folder), results=res)
        assert "This gap that present studies ignored motivates our study." in br11_rep
        assert "This gap that narrow scales omitted motivates our study." in br11_rep
        assert "This study addresses this gap that present studies ignored." in br11_rep
        assert "This gap, which biases factor loadings, motivates our study." in br11_rep
        assert "This gap, which undermines scalar invariance, motivates our study." in br11_rep
        assert "This gap, which poses a problem, motivates our study." in br11_rep
        assert "This gap, which has often overlooked ordinal thresholds, motivates our study." in br11_rep
        assert "This gap, which has biased factor loadings, motivates our study." in br11_rep
        assert "This gap, which limited parameter recovery, motivates our study." in br11_rep
        assert "This gap, which had undermined scalar invariance, motivates our study." in br11_rep
        assert "This gap, which does not have empirical support, motivates our study." in br11_rep
        assert "This gap, which did not have sufficient power, motivates our study." in br11_rep
        assert "This gap, which does have practical consequences, motivates our study." in br11_rep

        # Round 11 Should 1: uppercase-C \Cite and \Cites (plus global prenote/postnote parens)
        vocab_r11_tex = (
            "\\Cite{smith-registry-2020} and \\Cites(see)[p.~5]{jones-registry-2021}[p.~9]{doe-battery-2022} tested this."
        )
        vr11_rep, vr11_rec = prose_checks.repair_pipeline_vocabulary(vocab_r11_tex)
        assert vr11_rep == vocab_r11_tex
        assert vr11_rec["survivors"] == []
        assert "." not in prose_checks.b66_mask("\\Cite[p.~5]{a2020} tested this")

        cite_r11_tex = (
            "\\Cite[p.~5]{smith2020} reported roughly 23--24\\% per item. "
            "\\Cites{a2020}{b2021} noted that the six items were administered to the sample."
        )
        cr11_rep, _ = prose_checks.repair_reader_prose_artifacts(
            cite_r11_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert cr11_rep == cite_r11_tex

        # Round 11 Should 2: coordinate ', and/but the configural model...' preserves 'the' in cl_clean
        cfg_coord_tex = (
            "\\Textcite[p.~5]{wu2016} noted this, and the configural model yields RMSEA "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}."
        )
        cfg_confs = released_facts.claim_number_conflict_findings(
            cfg_coord_tex, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
        )
        assert len(cfg_confs) == 1
        cfg_rep, _ = prose_checks.repair_reader_prose_artifacts(
            cfg_coord_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "and the single-group ordinal model yields RMSEA" in cfg_rep

        # Round 11 Could 1: 30 KB single-sentence percentage payloads complete in < 0.35s
        for big_s in (
            ("$24\\%$ $\\pm$ $2\\%$ " * 1500)[:30000],
            ("roughly 23--24\\% $\\approx$ x " * 1000)[:30000],
        ):
            t0 = time.perf_counter()
            _, _ = prose_checks.repair_reader_prose_artifacts(
                big_s, str(folder), results=res, data_report=dr, spec=spec
            )
            assert (time.perf_counter() - t0) < 0.35


def test_b71_diff_review_round_twelve_restrictive_that_vp_unsorted_swaps_ido_overlap_and_linebreak_comment(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 12 item one: restrictive 'that' subject relatives do not swallow matrix VP, and wider obj_rel yields
        backref_r12_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps that remain matter. "
            "These three gaps that persist bias estimates. "
            "These three gaps that emerge limit inference. "
            "These three gaps that persist bias estimates in this sample. "
            "These three gaps that remain bias estimates reported in prior studies. "
            "These three gaps that have persisted bias estimates. "
            "These three gaps that can arise bias estimates. "
            "These three gaps that do not apply limit inference. "
            "These three gaps that lead authors ignored motivate our study. "
            "This study addresses these three gaps that lead authors ignored. "
            "These three gaps that support staff noted motivate our study. "
            "These three gaps that applied studies ignored motivate our study. "
            "These three gaps that applied researchers overlooked motivate our study. "
            "These three gaps that open debates ignored motivate our study. "
            "These three gaps that bias estimates fail. "
            "These three gaps that bias estimation fail."
        )
        br12_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r12_tex, str(folder), results=res)
        assert "This gap that remains matters." in br12_rep
        assert "This gap that persists biases estimates." in br12_rep
        assert "This gap that emerges limits inference." in br12_rep
        assert "This gap that persists biases estimates in this sample." in br12_rep
        assert "This gap that remains biases estimates reported in prior studies." in br12_rep
        assert "This gap that has persisted biases estimates." in br12_rep
        assert "This gap that can arise biases estimates." in br12_rep
        assert "This gap that does not apply limits inference." in br12_rep
        assert "This gap that lead authors ignored motivates our study." in br12_rep
        assert "This study addresses this gap that lead authors ignored." in br12_rep
        assert "This gap that support staff noted motivates our study." in br12_rep
        assert "This gap that applied studies ignored motivates our study." in br12_rep
        assert "This gap that applied researchers overlooked motivates our study." in br12_rep
        assert "This gap that open debates ignored motivates our study." in br12_rep
        assert "This gap that biases estimates fails." in br12_rep
        assert "This gap that biases estimation fails." in br12_rep

        # Round 12 item two (a): unsorted approx-first then exact-first swap in same sentence
        swap_both_tex = (
            "Model A has CFI \\val{results.measurement_results.P3_cfa.fit.cfi} and RMSEA "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, where approximate fit passes while exact fit fails, "
            "whereas Model B has SRMR \\val{results.measurement_results.P3_cfa.fit.srmr} and RMSEA "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so exact fit fails while approximate fit passes."
        )
        sw_confs = released_facts.claim_number_conflict_findings(
            swap_both_tex, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
        )
        assert len(sw_confs) == 2
        sw_rep, _ = prose_checks.repair_reader_prose_artifacts(
            swap_both_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "where comparative and residual fit pass while the RMSEA criterion fails," in sw_rep
        assert "so the RMSEA criterion fails while comparative and residual fit pass." in sw_rep
        assert "\\val{results.measurement_results.P3_cfa.fit.rmsea}" in sw_rep
        assert (
            released_facts.claim_number_conflict_findings(
                sw_rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )

        # Round 12 item two (b): inverted do/does/did <isubj> containing an inner spec-echo percentage
        ido_overlap_tex = (
            "Rarely does the roughly 24\\% subgroup range from 23\\% to 24\\%. "
            "Rarely did the roughly 24\\% subgroups range from 23\\% to 24\\%."
        )
        ido_rep, _ = prose_checks.repair_reader_prose_artifacts(
            ido_overlap_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "Rarely is the roughly one quarter subgroup roughly one quarter." in ido_rep
        assert "Rarely were the roughly one quarter subgroups roughly one quarter." in ido_rep
        ido_rep2, _ = prose_checks.repair_reader_prose_artifacts(
            ido_rep, str(folder), results=res, data_report=dr, spec=spec
        )
        assert ido_rep2 == ido_rep

        # Round 12 Should item: '\\' LaTeX line break before '%' comment does not flip math parity on commented '$'
        lb_tex = (
            "First line\\\\% comment with $50 budget\n"
            "Second line ($p < \\val{results.measurement_results.P3_cfa.fit.pvalue}$)."
        )
        lb_out, lb_rec = numbers.normalize_tex_units(lb_tex, ents)
        assert lb_out == "First line\\\\% comment with $50 budget\nSecond line ($p < .001$)."
        assert lb_rec["p_value_sign"] == 1


def test_b71_diff_review_round_thirteen_obj_rel_pp_paren_disc_ido_anchor_display_math_and_subord_cfg(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 13 item one: obj_rel + PP, passive reduced-relative participles, and parenthetical discourse connectors
        backref_r13_tex = (
            "Three gaps follow from this review. First, ordinal DIF is untested. "
            "These three gaps that lead authors ignored in prior studies motivate our study. "
            "These three gaps that lead authors noted in prior studies motivate our study. "
            "This study addresses these three gaps that lead authors noted in prior studies. "
            "These three gaps that support staff raised in prior studies motivate our study. "
            "These three gaps that present authors discussed in prior reviews motivate our study. "
            "These three gaps that prior studies ignored in this sample motivate our study. "
            "These three gaps that open debates highlighted in prior work motivate our study. "
            "These three gaps that follow limit inferences reported in prior studies. "
            "These three gaps, however, motivate our study. "
            "These three gaps that remain, however, are substantial."
        )
        br13_rep, _ = prose_checks.repair_reader_prose_artifacts(backref_r13_tex, str(folder), results=res)
        assert "This gap that lead authors ignored in prior studies motivates our study." in br13_rep
        assert "This gap that lead authors noted in prior studies motivates our study." in br13_rep
        assert "This study addresses this gap that lead authors noted in prior studies." in br13_rep
        assert "This gap that support staff raised in prior studies motivates our study." in br13_rep
        assert "This gap that present authors discussed in prior reviews motivates our study." in br13_rep
        assert "This gap that prior studies ignored in this sample motivates our study." in br13_rep
        assert "This gap that open debates highlighted in prior work motivates our study." in br13_rep
        assert "This gap that follows limits inferences reported in prior studies." in br13_rep
        assert "This gap, however, motivates our study." in br13_rep
        assert "This gap that remains, however, is substantial." in br13_rep

        # Round 13 item two: m_ido anchored to negative/restrictive inversion triggers (sparing who/where/contact do)
        ido_noninv_tex = (
            "Missingness rates among students who do participate range from 23\\% to 24\\%. "
            "Missingness rates in schools where students do skip items range from 23\\% to 24\\%. "
            "Subgroups we did sample range from 23\\% to 24\\%. "
            "Estimates the authors did obtain range from 23\\% to 24\\%. "
            "Subgroups that do so range from 23\\% to 24\\%."
        )
        ido_noninv_rep, _ = prose_checks.repair_reader_prose_artifacts(
            ido_noninv_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "Missingness rates among students who do participate are roughly one quarter." in ido_noninv_rep
        assert "Missingness rates in schools where students do skip items are roughly one quarter." in ido_noninv_rep
        assert "Subgroups we did sample are roughly one quarter." in ido_noninv_rep
        assert "Estimates the authors did obtain are roughly one quarter." in ido_noninv_rep
        assert "Subgroups that do so are roughly one quarter." in ido_noninv_rep

        # Round 13 item three: display-math environments (\begin{equation}, \begin{align*}) and \ensuremath{...}
        dmath_tex = (
            "\\begin{equation}\n"
            "\\chi^2 = 88.2,\\quad p < \\val{results.measurement_results.P3_cfa.fit.pvalue}\n"
            "\\end{equation}\n"
            "The test statistic has \\ensuremath{p < \\val{results.measurement_results.P3_cfa.fit.pvalue}} "
            "and \\ensuremath{p} < \\val{results.measurement_results.P3_cfa.fit.pvalue}."
        )
        dmath_out, dmath_rec = numbers.normalize_tex_units(dmath_tex, ents)
        assert "\\chi^2 = 88.2,\\quad p < .001\n\\end{equation}" in dmath_out
        assert "\\ensuremath{p < .001}" in dmath_out
        assert "and $p < .001$." in dmath_out
        assert dmath_rec["p_value_sign"] == 3

        # Round 13 Should item: introductory subordinate clause & steps.[1-9] invariance link + '\\\\%' / '\\\\$' parity
        grp_key = next(iter(res["measurement_results"]["P6_invariance"].keys()))
        dif_key = next(iter(res["measurement_results"]["P5_dif"].keys()))
        subord_cfg_tex = (
            f"Although scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}. "
            f"Scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "whereas the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}."
        )
        sc_confs = released_facts.claim_number_conflict_findings(
            subord_cfg_tex, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
        )
        assert len(sc_confs) == 2
        sc_rep, _ = prose_checks.repair_reader_prose_artifacts(
            subord_cfg_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert sc_rep.count(f"\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.0.fit.rmsea}}") == 2
        assert "single-group" not in sc_rep

        vocab_lb_tex = "First line\\\\% a measurement battery pipeline comment\nSecond line."
        vlb_rep, vlb_rec = prose_checks.repair_pipeline_vocabulary(vocab_lb_tex)
        assert vlb_rep == vocab_lb_tex
        assert vlb_rec["survivors"] == []

        dif_lb_tex = (
            "Note\\\\$N = 500$.\n"
            f"The likelihood-ratio test reaches \\val{{results.measurement_results.P5_dif.{dif_key}.rule.thresholds.p_overall}}."
        )
        dlb_rep, _ = prose_checks.repair_reader_prose_artifacts(
            dif_lb_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert f"reaches $p < \\val{{results.measurement_results.P5_dif.{dif_key}.rule.thresholds.p_overall}}$." in dlb_rep


def test_b71_diff_review_round_fourteen_present_obj_rel_pre_pp_cmod_cdo_rel_comment_nl_align_and_subord(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 14 item one: present/3sg/modal/do-negated obj_rel, pre-rel PP, contact obj_rel, psychometric PPs
        backref_pairs = [
            (
                "These three gaps that lead authors highlight motivate our study.",
                "This gap that lead authors highlight motivates our study.",
            ),
            (
                "These three gaps that lead authors ignore motivate our study.",
                "This gap that lead authors ignore motivates our study.",
            ),
            (
                "This study addresses these three gaps that lead authors ignore.",
                "This study addresses this gap that lead authors ignore.",
            ),
            (
                "These three gaps that prior studies ignore motivate our study.",
                "This gap that prior studies ignore motivates our study.",
            ),
            (
                "These three gaps that prior work ignores motivate our study.",
                "This gap that prior work ignores motivates our study.",
            ),
            (
                "These three gaps that lead research ignores motivate our study.",
                "This gap that lead research ignores motivates our study.",
            ),
            (
                "These three gaps that the literature leaves open motivate our study.",
                "This gap that the literature leaves open motivates our study.",
            ),
            (
                "These three gaps that a single-level model cannot capture motivate our study.",
                "This gap that a single-level model cannot capture motivates our study.",
            ),
            (
                "These three gaps that the prior report ignored motivate our study.",
                "This gap that the prior report ignored motivates our study.",
            ),
            (
                "These three gaps, which prior studies ignore, motivate our study.",
                "This gap, which prior studies ignore, motivates our study.",
            ),
            (
                "These three gaps that lead authors did not address motivate our study.",
                "This gap that lead authors did not address motivates our study.",
            ),
            (
                "These three gaps that single-level models cannot capture motivate our study.",
                "This gap that single-level models cannot capture motivates our study.",
            ),
            (
                "These three gaps in the literature that remain open motivate our study.",
                "This gap in the literature that remains open motivates our study.",
            ),
            (
                "These three gaps in prior work, which remain unresolved, motivate our study.",
                "This gap in prior work, which remains unresolved, motivates our study.",
            ),
            (
                "These three gaps in prior studies that use continuous scoring motivate our study.",
                "This gap in prior studies that use continuous scoring motivates our study.",
            ),
            (
                "These three gaps in measurement invariance motivate our study.",
                "This gap in measurement invariance motivates our study.",
            ),
            (
                "These three gaps between the models motivate our study.",
                "This gap between the models motivates our study.",
            ),
            (
                "These three gaps among prior studies motivate our study.",
                "This gap among prior studies motivates our study.",
            ),
            (
                "These three gaps we identified in the review motivate our study.",
                "This gap we identified in the review motivates our study.",
            ),
        ]
        for inp_s, exp_s in backref_pairs:
            full_in = "Three gaps follow from this review. First, ordinal DIF is untested. " + inp_s
            rep_once, _ = prose_checks.repair_reader_prose_artifacts(full_in, str(folder), results=res)
            rep_twice, _ = prose_checks.repair_reader_prose_artifacts(rep_once, str(folder), results=res)
            assert rep_once == rep_twice
            assert rep_once.split("untested. ", 1)[1] == exp_s

        # Round 14 item two: m_cmod / m_cdo embedded relative clause boundary + _subj_is_plural across commas/relatives
        spec_rel_pairs = [
            (
                "Missingness rates among students who did not respond exceed one fifth and range from 23\\% to 24\\%.",
                "Missingness rates among students who did not respond exceed one fifth and are roughly one quarter.",
            ),
            (
                "Subgroups that did participate cluster together and range from 23\\% to 24\\%.",
                "Subgroups that did participate cluster together and are roughly one quarter.",
            ),
            (
                "Missingness rates in schools where one cohort did not participate cluster by grade and range from 23\\% to 24\\%.",
                "Missingness rates in schools where one cohort did not participate cluster by grade and are roughly one quarter.",
            ),
            (
                "Missingness rates for items that can be skipped exceed one fifth and range from 23\\% to 24\\%.",
                "Missingness rates for items that can be skipped exceed one fifth and are roughly one quarter.",
            ),
            (
                "Subgroups that tend to drop out cluster by school and range from 23\\% to 24\\%.",
                "Subgroups that tend to drop out cluster by school and are roughly one quarter.",
            ),
            (
                "Missingness rates in subgroups we did not sample exceed one fifth and range from 23\\% to 24\\%.",
                "Missingness rates in subgroups we did not sample exceed one fifth and are roughly one quarter.",
            ),
            (
                "Analysts note that pre-exclusion missingness did not exceed the cutoff or range from 23\\% to 24\\%.",
                "Analysts note that pre-exclusion missingness did not exceed the cutoff and was not roughly one quarter.",
            ),
            (
                "The report noted that item missingness rates ranged from 23\\% to 24\\%.",
                "The report noted that item missingness rates were roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness in this sample did not exceed the cutoff or range from 23\\% to 24\\%.",
                "Pre-exclusion missingness in this sample did not exceed the cutoff and was not roughly one quarter.",
            ),
            (
                "That missingness rate can exceed one fifth and range from 23\\% to 24\\%.",
                "That missingness rate can exceed one fifth and be roughly one quarter.",
            ),
            (
                "Item missingness rates, however, ranged from 23\\% to 24\\%.",
                "Item missingness rates, however, were roughly one quarter.",
            ),
            (
                "Item missingness rates, which were unmodeled, ranged from 23\\% to 24\\%.",
                "Item missingness rates, which were unmodeled, were roughly one quarter.",
            ),
            (
                "Item missingness rates that exceeded the cutoff ranged from 23\\% to 24\\%.",
                "Item missingness rates that exceeded the cutoff were roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness that affected six items ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness that affected six items was roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in spec_rel_pairs:
            rep_s1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            rep_s2, _ = prose_checks.repair_reader_prose_artifacts(
                rep_s1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert rep_s1 == rep_s2
            assert rep_s1 == exp_s

        # Round 14 item three: comment-newline boundary preservation + align/eqnarray & alignment tabs
        for cmt_nl_doc in (
            "\\begin{equation}\n\\chi^2 = 88.2 % note about p\n< \\val{results.measurement_results.P3_cfa.fit.pvalue}\n\\end{equation}",
            "Text % see p\n= \\val{results.measurement_results.P3_cfa.fit.pvalue} here.",
            "Text % see \\ensuremath{p}\n< \\val{results.measurement_results.P3_cfa.fit.pvalue} here.",
            "Text % the p-value\nof \\val{results.measurement_results.P3_cfa.fit.pvalue} here.",
            "Text % (\n\\val{results.measurement_results.P3_cfa.fit.pvalue}) here.",
        ):
            c_out, c_rec = numbers.normalize_tex_units(cmt_nl_doc, ents)
            assert c_out == cmt_nl_doc
            assert c_rec["p_value_sign"] == 0

        align_tex = (
            "\\begin{align*}\n"
            "\\chi^2 &= 88.2, & p &= \\val{results.measurement_results.P3_cfa.fit.pvalue}\\\\\n"
            "z &= 9.4, & p &< \\val{results.measurement_results.P3_cfa.fit.pvalue}\n"
            "\\end{align*}\n"
            "\\begin{eqnarray*}\n"
            "p &=& \\val{results.measurement_results.P3_cfa.fit.pvalue}\n"
            "\\end{eqnarray*}"
        )
        al_out, al_rec = numbers.normalize_tex_units(align_tex, ents)
        assert al_rec["p_value_sign"] == 3
        assert "p & < .001\\\\" in al_out
        assert "p & < .001\n\\end{align*}" in al_out
        assert "p & < & .001" in al_out

        # Round 14 Should item: because/since/despite/yet/even though B71-1a splitters + \\\\% comment parity
        grp_key = next(iter(res["measurement_results"]["P6_invariance"].keys()))
        for cfg_sub_s in (
            f"Because scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            f"Despite scalar invariance holding (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "Although the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
            f"scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}).",
            f"Scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "yet the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            f"Scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "even though the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
        ):
            cs_confs = released_facts.claim_number_conflict_findings(
                cfg_sub_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert len(cs_confs) == 1
            cs_rep, _ = prose_checks.repair_reader_prose_artifacts(
                cfg_sub_s, str(folder), results=res, data_report=dr, spec=spec
            )
            assert f"\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.0.fit.rmsea}}" in cs_rep

        mask_cmt_tex = (
            "The configural model\\\\% comment mentioning \\item inside\n"
            "yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}."
        )
        mc_rep, _ = prose_checks.repair_reader_prose_artifacts(
            mask_cmt_tex, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "The single-group ordinal model\\\\% comment mentioning \\item inside\n" in mc_rep

        jf_cmt_tex = (
            "\\documentclass[man]{apa7}\n\\shorttitle{HEAD}\n\\title{Title}\n\\abstract{Text.}\n"
            "\\begin{document}\n\\section{Introduction}\nRQ1: test?\n\\section{Literature Review}\nPrior.\n"
            "\\section{Method}\nSample and data use scales and estimation unweighted.\\\\% single-level estimation is used.\n"
            "\\section{Results}\nRes.\n\\section{Discussion}\nPractical implications.\n\\printbibliography\n\\end{document}\n"
        )
        assert "JF_METHOD_NO_CLUSTERING" in journal_format.check_journal_format(jf_cmt_tex).codes


def test_b71_diff_review_round_fifteen_3sg_homographs_contact_rel_that_guards_catenative_pronouns_and_cfg_split(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 15 item one: 3sg noun-homograph obj_rel verbs vs 2-word/det subj_rel objects + pre-PP/agent contact relatives
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "
        backref_r15_pairs = [
            (
                "These three gaps that the literature notes motivate our study.",
                "This gap that the literature notes motivates our study.",
            ),
            (
                "These three gaps that research notes motivate our study.",
                "This gap that research notes motivates our study.",
            ),
            (
                "These three gaps that prior work reports motivate our study.",
                "This gap that prior work reports motivates our study.",
            ),
            (
                "These three gaps that existing software uses motivate our study.",
                "This gap that existing software uses motivates our study.",
            ),
            (
                "These three gaps that our study tests motivate this analysis.",
                "This gap that our study tests motivates this analysis.",
            ),
            (
                "These three gaps that the technical report documents motivate our study.",
                "This gap that the technical report documents motivates our study.",
            ),
            (
                "These three gaps that the baseline CFA models motivate our study.",
                "This gap that the baseline CFA models motivates our study.",
            ),
            (
                "These three gaps that the scale measures motivate our study.",
                "This gap that the scale measures motivates our study.",
            ),
            (
                "These three gaps that the CFA estimates motivate our study.",
                "This gap that the CFA estimates motivates our study.",
            ),
            (
                "These three gaps that lead research reports motivate our study.",
                "This gap that lead research reports motivates our study.",
            ),
            (
                "These three gaps that present work uses motivate our study.",
                "This gap that present work uses motivates our study.",
            ),
            (
                "These three gaps that narrow work notes motivate our study.",
                "This gap that narrow work notes motivates our study.",
            ),
            (
                "This study addresses these three gaps that present work uses.",
                "This study addresses this gap that present work uses.",
            ),
            (
                "This study addresses these three gaps that lead research reports.",
                "This study addresses this gap that lead research reports.",
            ),
            (
                "These three gaps that bias estimates motivate our study.",
                "This gap that biases estimates motivates our study.",
            ),
            (
                "These three gaps that bias item estimates motivate our study.",
                "This gap that biases item estimates motivates our study.",
            ),
            (
                "These three gaps that bias the estimates motivate our study.",
                "This gap that biases the estimates motivates our study.",
            ),
            (
                "These three gaps that present the models motivate our study.",
                "This gap that presents the models motivates our study.",
            ),
            (
                "These three gaps that limit factor models motivate our study.",
                "This gap that limits factor models motivates our study.",
            ),
            (
                "These three gaps that distort score reports motivate our study.",
                "This gap that distorts score reports motivates our study.",
            ),
            (
                "These three gaps in the literature we identified motivate our study.",
                "This gap in the literature we identified motivates our study.",
            ),
            (
                "These three gaps researchers ignore motivate our study.",
                "This gap researchers ignore motivates our study.",
            ),
        ]
        for inp_s, exp_s in backref_r15_pairs:
            r1_out, _ = prose_checks.repair_reader_prose_artifacts(lead_s + inp_s, str(folder), results=res)
            r2_out, _ = prose_checks.repair_reader_prose_artifacts(r1_out, str(folder), results=res)
            assert r1_out == r2_out
            assert r1_out.split("untested. ", 1)[1] == exp_s

        # Round 15 item two: demonstrative/subordinate/copular/noun-complement 'that', catenative 'to', rel+coord VP, plural pronouns
        spec_r15_pairs = [
            (
                "Missingness rates above that cutoff did not exceed one fifth or range from 23\\% to 24\\%.",
                "Missingness rates above that cutoff did not exceed one fifth and were not roughly one quarter.",
            ),
            (
                "Item missingness rates in that sample ranged from 23\\% to 24\\%.",
                "Item missingness rates in that sample were roughly one quarter.",
            ),
            (
                "Items were screened so that missingness rates did not exceed one fifth or range from 23\\% to 24\\%.",
                "Items were screened so that missingness rates did not exceed one fifth and were not roughly one quarter.",
            ),
            (
                "The extract was filtered so that the item missingness rates ranged from 23\\% to 24\\%.",
                "The extract was filtered so that the item missingness rates were roughly one quarter.",
            ),
            (
                "One limitation is that the item missingness rates ranged from 23\\% to 24\\%.",
                "One limitation is that the item missingness rates were roughly one quarter.",
            ),
            (
                "One limitation is that the missingness rates did not exceed one fifth or range from 23\\% to 24\\%.",
                "One limitation is that the missingness rates did not exceed one fifth and were not roughly one quarter.",
            ),
            (
                "Given that the item missingness rates ranged from 23\\% to 24\\%, listwise deletion is avoided.",
                "Given that the item missingness rates were roughly one quarter, listwise deletion is avoided.",
            ),
            (
                "Despite the fact that the item missingness rates ranged from 23\\% to 24\\%, precision remained high.",
                "Despite the fact that the item missingness rates were roughly one quarter, precision remained high.",
            ),
            (
                "Pre-exclusion missingness cannot appear to exceed one fifth or range from 23\\% to 24\\%.",
                "Pre-exclusion missingness cannot appear to exceed one fifth or be roughly one quarter.",
            ),
            (
                "Item missingness rates cannot appear to substantially exceed one fifth and range from 23\\% to 24\\%.",
                "Item missingness rates cannot appear to substantially exceed one fifth and be roughly one quarter.",
            ),
            (
                "Item missingness rates that exceeded the cutoff remained high and ranged from 23\\% to 24\\%.",
                "Item missingness rates that exceeded the cutoff remained high and were roughly one quarter.",
            ),
            (
                "Subgroups that did not merge clustered by region and ranged from 23\\% to 24\\%.",
                "Subgroups that did not merge clustered by region and were roughly one quarter.",
            ),
            (
                "Item missingness rates we observed in the extract clustered by school and ranged from 23\\% to 24\\%.",
                "Item missingness rates we observed in the extract clustered by school and were roughly one quarter.",
            ),
            (
                "Missingness rates varied across items. They ranged from 23\\% to 24\\%.",
                "Missingness rates varied across items. They were roughly one quarter.",
            ),
            (
                "Missingness rates varied across items; they almost always ranged from 23\\% to 24\\%.",
                "Missingness rates varied across items; they almost always were roughly one quarter.",
            ),
            (
                "Two missingness summaries are reported. Both ranged from 23\\% to 24\\%.",
                "Two missingness summaries are reported. Both were roughly one quarter.",
            ),
            (
                "Item missingness rates are high. These ranged from 23\\% to 24\\%.",
                "Item missingness rates are high. These were roughly one quarter.",
            ),
            (
                "Item missingness rates were high. Those ranged from 23\\% to 24\\%.",
                "Item missingness rates were high. Those were roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in spec_r15_pairs:
            rep_s1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            rep_s2, _ = prose_checks.repair_reader_prose_artifacts(
                rep_s1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert rep_s1 == rep_s2
            assert rep_s1 == exp_s

        # Round 15 Should item: symmetric contrastive/subordinate Clause 1 vs Clause 2 splitters in B71-1a
        grp_key = next(iter(res["measurement_results"]["P6_invariance"].keys()))
        for neg_cfg_s in (
            "Whereas the configural model stratifies by gender, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Although the configural model estimates sex-specific loadings, the single-group CFA yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "While the configural CFA separates male and female groups, our pooled model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "The configural model stratifies by gender, but our single-group CFA yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    neg_cfg_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            neg_rep, _ = prose_checks.repair_reader_prose_artifacts(
                neg_cfg_s, str(folder), results=res, data_report=dr, spec=spec
            )
            assert neg_rep == neg_cfg_s

        full_samp_cfg_s = (
            f"Although scalar invariance holds (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "in the full sample the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}."
        )
        assert (
            len(
                released_facts.claim_number_conflict_findings(
                    full_samp_cfg_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
            )
            == 1
        )
        full_samp_rep, _ = prose_checks.repair_reader_prose_artifacts(
            full_samp_cfg_s, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "in the full sample the single-group ordinal CFA fails the RMSEA cutoff" in full_samp_rep
        assert (
            released_facts.claim_number_conflict_findings(
                full_samp_rep, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )

        for pos_cfg_s in (
            f"Although metric, scalar, and strict invariance hold (\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.2.fit.cfi}}), "
            "the configural CFA fails the RMSEA cutoff at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
        ):
            pos_confs = released_facts.claim_number_conflict_findings(
                pos_cfg_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert len(pos_confs) == 1
            pos_rep, _ = prose_checks.repair_reader_prose_artifacts(
                pos_cfg_s, str(folder), results=res, data_report=dr, spec=spec
            )
            assert f"\\val{{results.measurement_results.P6_invariance.{grp_key}.steps.0.fit.rmsea}}" in pos_rep


def test_b71_diff_review_round_sixteen_homograph_gating_coord_vp_contact_rel_preps_adverbs_and_bare_cfg_split(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 16 item one: base homographs gated vs 2-word subj_rel objects, 2-word non-verb subjects, 3-word det subjects, obj-comp adj
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "
        r16_backref_pairs = [
            (
                "These three gaps that limit model fit motivate our study.",
                "This gap that limits model fit motivates our study.",
            ),
            (
                "These three gaps that bias model fit motivate our study.",
                "This gap that biases model fit motivates our study.",
            ),
            (
                "These three gaps that affect score use motivate our study.",
                "This gap that affects score use motivates our study.",
            ),
            (
                "These three gaps that limit empirical support motivate our study.",
                "This gap that limits empirical support motivates our study.",
            ),
            (
                "These three gaps that hold sample size constant motivate our study.",
                "This gap that holds sample size constant motivates our study.",
            ),
            (
                "These three gaps that measurement theory notes motivate our study.",
                "This gap that measurement theory notes motivates our study.",
            ),
            (
                "These three gaps that ordinal CFA models motivate our study.",
                "This gap that ordinal CFA models motivates our study.",
            ),
            (
                "These three gaps that categorical CFA estimates motivate our study.",
                "This gap that categorical CFA estimates motivates our study.",
            ),
            (
                "These three gaps that survey research reports motivate our study.",
                "This gap that survey research reports motivates our study.",
            ),
            (
                "These three gaps that modern software uses motivate our study.",
                "This gap that modern software uses motivates our study.",
            ),
            (
                "These three gaps that the baseline ordinal CFA models motivate our study.",
                "This gap that the baseline ordinal CFA models motivates our study.",
            ),
            (
                "These three gaps that present analysis shows motivate our study.",
                "This gap that present analysis shows motivates our study.",
            ),
            (
                "These three gaps that test developers use motivate our study.",
                "This gap that test developers use motivates our study.",
            ),
            (
                "These three gaps that fit indices do not measure motivate our study.",
                "This gap that fit indices do not measure motivates our study.",
            ),
        ]
        for inp_s, exp_s in r16_backref_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(lead_s + inp_s, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1.split("untested. ", 1)[1] == exp_s

        # Round 16 item two: cn_head coordinated VP preservation, due/prior/relative to + at/during/into PPs, non-ly adverbs
        r16_spec_pairs = [
            (
                "Item missingness rates exceeded the cutoff and ranged from 23\\% to 24\\%.",
                "Item missingness rates exceeded the cutoff and were roughly one quarter.",
            ),
            (
                "Item missingness rates neither exceeded the cutoff nor ranged from 23\\% to 24\\%.",
                "Item missingness rates neither exceeded the cutoff nor were roughly one quarter.",
            ),
            (
                "Missingness due to routing decisions ranged from 23\\% to 24\\%.",
                "Missingness due to routing decisions was roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness relative to prior studies ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness relative to prior studies was roughly one quarter.",
            ),
            (
                "Missingness at the six items ranged from 23\\% to 24\\%.",
                "Missingness at the six items was roughly one quarter.",
            ),
            (
                "Missingness during field trials ranged from 23\\% to 24\\%.",
                "Missingness during field trials was roughly one quarter.",
            ),
            (
                "Missingness into the later modules ranged from 23\\% to 24\\%.",
                "Missingness into the later modules was roughly one quarter.",
            ),
            (
                "Item missingness rates prior to exclusions ranged from 23\\% to 24\\%.",
                "Item missingness rates prior to exclusions were roughly one quarter.",
            ),
            (
                "Missingness rates did not exceed one fifth or even range from 23\\% to 24\\%.",
                "Missingness rates did not exceed one fifth and were not even roughly one quarter.",
            ),
            (
                "Missingness did not exceed one fifth or ever range from 23\\% to 24\\%.",
                "Missingness did not exceed one fifth and was not ever roughly one quarter.",
            ),
            (
                "Item missingness rates cannot exceed one fifth or even range from 23\\% to 24\\%.",
                "Item missingness rates cannot exceed one fifth or even be roughly one quarter.",
            ),
            (
                "Missingness has often ranged from 23\\% to 24\\%.",
                "Missingness has often been roughly one quarter.",
            ),
            (
                "Missingness could still range from 23\\% to 24\\%.",
                "Missingness could still be roughly one quarter.",
            ),
            (
                "Missingness may also range from 23\\% to 24\\%.",
                "Missingness may also be roughly one quarter.",
            ),
            (
                "Missingness was still ranging from 23\\% to 24\\%.",
                "Missingness was still roughly one quarter.",
            ),
            (
                "Item missingness rates did not always range from 23\\% to 24\\%.",
                "Item missingness rates were not always roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in r16_spec_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == exp_s

        # Round 16 Should item: determinerless Clause 2 subjects in B71-1a contrastive splitters
        for s_neg in (
            "Whereas the configural model stratifies by gender, ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Although the configural model estimates group-specific loadings, full-sample estimation yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "While the configural CFA separates male and female groups, numeric ML estimation yields CFI \\val{results.measurement_results.P3_cfa_numeric_sensitivity.fit.cfi}.",
            "The configural model stratifies by gender, but full-sample estimation yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "Whereas the configural model stratifies by gender, treating items as continuous yields CFI \\val{results.measurement_results.P3_cfa_numeric_sensitivity.fit.cfi}.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg


def test_b71_diff_review_round_seventeen_osubj_aux_causatives_redos_coord_rel_vp_polarity_and_cfg_lead_adv(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()

    with _activate(tmp_path) as folder:
        spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
        ntex = _write_run_files(folder, res, dr, spec=spec)
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "

        # Round 17 item one: osubj_aux gating on attributive NPs, how/why clauses, and causative help/make/let
        r17_backref_pairs = [
            (
                "These three gaps that limit fit can affect model estimates.",
                "This gap that limits fit can affect model estimates.",
            ),
            (
                "These three gaps that limit fit can shape test use.",
                "This gap that limits fit can shape test use.",
            ),
            (
                "These three gaps that limit fit do not affect model fit.",
                "This gap that limits fit does not affect model fit.",
            ),
            (
                "These three gaps that affect fit may limit test use.",
                "This gap that affects fit may limit test use.",
            ),
            (
                "These three gaps that limit fit can restrict model estimates.",
                "This gap that limits fit can restrict model estimates.",
            ),
            (
                "These three gaps that bias scores can limit model fit.",
                "This gap that biases scores can limit model fit.",
            ),
            (
                "The results show how these three gaps that limit fit can hold in practice.",
                "The results show how this gap that limits fit can hold in practice.",
            ),
            (
                "The results show how these three gaps motivate our study.",
                "The results show how this gap motivates our study.",
            ),
            (
                "This review explains why these three gaps matter in practice.",
                "This review explains why this gap matters in practice.",
            ),
            (
                "These three gaps that help researchers test invariance motivate our study.",
                "This gap that helps researchers test invariance motivates our study.",
            ),
            (
                "These three gaps that help researchers explain group differences motivate our study.",
                "This gap that helps researchers explain group differences motivates our study.",
            ),
            (
                "These three gaps that make researchers question fit motivate our study.",
                "This gap that makes researchers question fit motivates our study.",
            ),
            (
                "These three gaps that let analysts ignore DIF motivate our study.",
                "This gap that lets analysts ignore DIF motivates our study.",
            ),
            (
                "These three gaps that test developers use motivate our study.",
                "This gap that test developers use motivates our study.",
            ),
            (
                "These three gaps that fit indices do not measure motivate our study.",
                "This gap that fit indices do not measure motivates our study.",
            ),
            (
                "These three gaps that model comparisons reveal motivate our study.",
                "This gap that model comparisons reveal motivates our study.",
            ),
        ]
        for inp_s, exp_s in r17_backref_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(lead_s + inp_s, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1.split("untested. ", 1)[1] == exp_s

        # Round 17 item two: ReDoS-free disjoint adverbs, coordinated VP + relative clause / irregular verb, pre-neg adverbs, polarity/hedges
        r17_spec_pairs = [
            (
                "Item missingness rates exceeded the cutoff that we set and ranged from 23\\% to 24\\%.",
                "Item missingness rates exceeded the cutoff that we set and were roughly one quarter.",
            ),
            (
                "Missingness exceeded the cutoffs that prior studies used and ranged from 23\\% to 24\\%.",
                "Missingness exceeded the cutoffs that prior studies used and was roughly one quarter.",
            ),
            (
                "Item missingness rates met our screening rule and ranged from 23\\% to 24\\%.",
                "Item missingness rates met our screening rule and were roughly one quarter.",
            ),
            (
                "Missingness has still not ranged from 23\\% to 24\\%.",
                "Missingness has still not been roughly one quarter.",
            ),
            (
                "Missingness has often not ranged from 23\\% to 24\\%.",
                "Missingness has often not been roughly one quarter.",
            ),
            (
                "Missingness may still not range from 23\\% to 24\\%.",
                "Missingness may still not be roughly one quarter.",
            ),
            (
                "Missingness could also not range from 23\\% to 24\\%.",
                "Missingness could also not be roughly one quarter.",
            ),
            (
                "Missingness could also not have ranged from 23\\% to 24\\%.",
                "Missingness could also not have been roughly one quarter.",
            ),
            (
                "Missingness did barely range from 23\\% to 24\\%.",
                "Missingness was barely one quarter.",
            ),
            (
                "Missingness did hardly range from 23\\% to 24\\%.",
                "Missingness was hardly one quarter.",
            ),
            (
                "Missingness did scarcely range from 23\\% to 24\\%.",
                "Missingness was scarcely one quarter.",
            ),
            (
                "Item missingness rates did not necessarily range from 23\\% to 24\\%.",
                "Item missingness rates were not necessarily roughly one quarter.",
            ),
            (
                "Item missingness rates did not uniformly range from 23\\% to 24\\%.",
                "Item missingness rates were not uniformly roughly one quarter.",
            ),
            (
                "Item missingness rates did not only range from 23\\% to 24\\%.",
                "Item missingness rates were not only roughly one quarter.",
            ),
            (
                "Missingness rates did not exceed one fifth or roughly range from 23\\% to 24\\%.",
                "Missingness rates did not exceed one fifth and were not roughly one quarter.",
            ),
            (
                "Missingness did exceed one fifth and roughly range from 23\\% to 24\\%.",
                "Missingness did exceed one fifth and was roughly one quarter.",
            ),
            (
                "Missingness was roughly ranging from 23\\% to 24\\%.",
                "Missingness was roughly one quarter.",
            ),
            (
                "Missingness did merely range from 23\\% to 24\\%.",
                "Missingness was roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in r17_spec_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == exp_s

        # ReDoS regression guard (< 0.15s on repeated -ly adverbs)
        t_r0 = time.perf_counter()
        redos_s1 = "Missingness did " + ("rarely " * 25) + "not range from 23\\% to 24\\%."
        redos_s2 = "Missingness " + ("nearly " * 25) + "in items ranged from 23\\% to 24\\%."
        _ = prose_checks.repair_reader_prose_artifacts(redos_s1, str(folder), results=res, data_report=dr, spec=spec)
        _ = prose_checks.repair_reader_prose_artifacts(redos_s2, str(folder), results=res, data_report=dr, spec=spec)
        assert (time.perf_counter() - t_r0) < 0.25

        # Round 17 Should item: single-level, conditional openers, and Clause-2 discourse lead-ins in B71-1a
        for s_neg in (
            "Whereas the configural model stratifies by gender, single-level estimation yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "The configural model stratifies by gender, but single-level estimation yields RMSEA \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            "Although the configural model stratifies by gender, here the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Whereas the configural model stratifies by gender, by contrast, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Whereas the configural model stratifies by gender, here ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "If the configural model is bypassed, ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg

        s_pos = (
            "Although metric and scalar steps hold, here the configural CFA fails at "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}."
        )
        o_pos, _ = prose_checks.repair_reader_prose_artifacts(
            s_pos, str(folder), results=res, data_report=dr, spec=spec
        )
        assert "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}" in o_pos


def test_b71_diff_review_round_eighteen_bare_pl_verbs_make_comp_ly_nouns_do_preadv_fadv_and_cfg_contrast(
    tmp_path: Path,
) -> None:
    """Round 18 diff-review regressions: R18-M1, R18-M2, and R18-S1."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r18_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "

        r18_m1_pairs = [
            (
                "These three gaps that limit fit affect model fit.",
                "This gap that limits fit affects model fit.",
            ),
            (
                "These three gaps that limit fit restrict model estimates.",
                "This gap that limits fit restricts model estimates.",
            ),
            (
                "These three gaps that bias scores constrain test use.",
                "This gap that biases scores constrains test use.",
            ),
            (
                "These three gaps that limit fit matter for practice.",
                "This gap that limits fit matters for practice.",
            ),
            (
                "These three gaps that address subject matter motivate our study.",
                "This gap that addresses subject matter motivates our study.",
            ),
            (
                "These three gaps that make invariance unclear limit model fit.",
                "This gap that makes invariance unclear limits model fit.",
            ),
            (
                "These three gaps that make scores noisy affect test use.",
                "This gap that makes scores noisy affects test use.",
            ),
            (
                "These three gaps that make interpretation difficult affect model fit.",
                "This gap that makes interpretation difficult affects model fit.",
            ),
            (
                "These three gaps that make sense affect model fit.",
                "This gap that makes sense affects model fit.",
            ),
            (
                "These three gaps that make it hard to compare groups motivate our study.",
                "This gap that makes it hard to compare groups motivates our study.",
            ),
            (
                "These three gaps that make invariance difficult to establish motivate our study.",
                "This gap that makes invariance difficult to establish motivates our study.",
            ),
            (
                "These three gaps that the scholarly literature omits motivate our study.",
                "This gap that the scholarly literature omits motivates our study.",
            ),
            (
                "These three gaps that scholarly reviews ignore motivate our study.",
                "This gap that scholarly reviews ignore motivates our study.",
            ),
            (
                "These three gaps that family support shapes motivate our study.",
                "This gap that family support shapes motivates our study.",
            ),
            (
                "These three gaps that timely studies address motivate our study.",
                "This gap that timely studies address motivates our study.",
            ),
            (
                "These three gaps that likely reviewers raise motivate our study.",
                "This gap that likely reviewers raise motivates our study.",
            ),
            (
                "These three gaps likely motivate our study.",
                "This gap likely motivates our study.",
            ),
            (
                "These three gaps that narrow scales omitted motivate our study.",
                "This gap that narrow scales omitted motivates our study.",
            ),
        ]
        for inp_s, exp_s in r18_m1_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                lead_s + inp_s, str(folder), results=res
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res
            )
            assert o1 == o2
            assert o1.split("untested. ", 1)[1] == exp_s

        r18_m2_pairs = [
            (
                "Missingness did still not range from 23\\% to 24\\%.",
                "Missingness was still not roughly one quarter.",
            ),
            (
                "Missingness does often not range from 23\\% to 24\\%.",
                "Missingness is often not roughly one quarter.",
            ),
            (
                "Item missingness rates did also not range from 23\\% to 24\\%.",
                "Item missingness rates were also not roughly one quarter.",
            ),
            (
                "Missingness did cluster in specific schools and not range from 23\\% to 24\\%.",
                "Missingness did cluster in specific schools and was not roughly one quarter.",
            ),
            (
                "Missingness did cluster in specific schools but not range from 23\\% to 24\\%.",
                "Missingness did cluster in specific schools but was not roughly one quarter.",
            ),
            (
                "Item missingness rates did not cluster in one item but range from 23\\% to 24\\%.",
                "Item missingness rates did not cluster in one item but were roughly one quarter.",
            ),
            (
                "Item missingness rates did not cluster in one item and instead range from 23\\% to 24\\%.",
                "Item missingness rates did not cluster in one item and were instead roughly one quarter.",
            ),
            (
                "Rarely did missingness roughly range from 23\\% to 24\\%.",
                "Rarely was missingness roughly one quarter.",
            ),
            (
                "Item missingness rates exceeded the cutoff and often ranged from 23\\% to 24\\%.",
                "Item missingness rates exceeded the cutoff and often were roughly one quarter.",
            ),
            (
                "Item missingness rates exceeded one fifth and roughly ranged from 23\\% to 24\\%.",
                "Item missingness rates exceeded one fifth and were roughly one quarter.",
            ),
            (
                "Missingness roughly ranged from 23\\% to 24\\% per item.",
                "Missingness was roughly one quarter of records per item.",
            ),
            (
                "Missingness barely ranged from 23\\% to 24\\%.",
                "Missingness was barely one quarter.",
            ),
            (
                "Missingness roughly ranges from 23\\% to 24\\%.",
                "Missingness is roughly one quarter.",
            ),
            (
                "Item missingness rates roughly range from 23\\% to 24\\%.",
                "Item missingness rates are roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in r18_m2_pairs:
            c_pre = released_facts.claim_number_conflict_findings(
                inp_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert len(c_pre) == 1
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == exp_s
            c_post = released_facts.claim_number_conflict_findings(
                o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert c_post == []

        for s_neg in (
            "In contrast to the configural model, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "In contrast with the configural model, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Unlike in the configural model, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "The single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} in contrast to the configural model.",
            "Initial fit reaches CFI \\val{results.measurement_results.P3_cfa.fit.cfi} in contrast to the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} unlike in the configural model.",
            "Before fitting the configural model, the single-group CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "After fitting the single-group model (CFI \\val{results.measurement_results.P3_cfa.fit.cfi}), we estimate the configural model.",
            "Without fitting the configural model, single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "The configural model stratifies by gender, and across all schools the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg

        s_pos_r18 = (
            "After screening items, the configural CFA fails at "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline."
        )
        o_pos_r18, _ = prose_checks.repair_reader_prose_artifacts(
            s_pos_r18, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}"
            in o_pos_r18
        )


def test_b71_diff_review_round_nineteen_only_redos_subj_advs_ido_minimizer_caus_comp_bare_np2_and_cfg_prep(
    tmp_path: Path,
) -> None:
    """Round 19 diff-review regressions: R19-M1, R19-M2, and R19-S1."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r19_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "

        # Round 19 Must-one ReDoS guard on repeated 'only ' (< 0.15s)
        t_only0 = time.perf_counter()
        redos_only1 = "Missingness did " + ("only " * 22) + "clustering ranged from 23\\% to 24\\%."
        redos_only2 = "Missingness " + ("only " * 22) + "ranged from 23\\% to 24\\%."
        _ = prose_checks.repair_reader_prose_artifacts(
            redos_only1, str(folder), results=res, data_report=dr, spec=spec
        )
        _ = prose_checks.repair_reader_prose_artifacts(
            redos_only2, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (time.perf_counter() - t_only0) < 0.15

        # Round 19 Must-one non-ly pre-verbal adverbs in _subj_is_plural & m_ido minimizers
        r19_m1_pairs = [
            (
                "Pre-exclusion missingness sometimes ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness sometimes was roughly one quarter.",
            ),
            (
                "Item missingness rates seldom ranged from 23\\% to 24\\%.",
                "Item missingness rates seldom were roughly one quarter.",
            ),
            (
                "Item missingness rates here ranged from 23\\% to 24\\%.",
                "Item missingness rates here were roughly one quarter.",
            ),
            (
                "Item missingness rates already ranged from 23\\% to 24\\%.",
                "Item missingness rates already were roughly one quarter.",
            ),
            (
                "Item missingness rates nonetheless ranged from 23\\% to 24\\%.",
                "Item missingness rates nonetheless were roughly one quarter.",
            ),
            (
                "Item missingness rates thus ranged from 23\\% to 24\\%.",
                "Item missingness rates thus were roughly one quarter.",
            ),
            (
                "Item missingness rates instead exceeded one fifth and ranged from 23\\% to 24\\%.",
                "Item missingness rates instead exceeded one fifth and were roughly one quarter.",
            ),
            (
                "Rarely did missingness barely range from 23\\% to 24\\%.",
                "Rarely was missingness barely one quarter.",
            ),
            (
                "Rarely did missingness simply range from 23\\% to 24\\%.",
                "Rarely was missingness roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in r19_m1_pairs:
            c_pre = released_facts.claim_number_conflict_findings(
                inp_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert len(c_pre) == 1
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == exp_s
            c_post = released_facts.claim_number_conflict_findings(
                o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert c_post == []

        # R19-M2: make <NP> <comp_adj>, make it/them <adj> to <inf>, help <bare_inf>, bare 2-word NP, obscure, subject matter
        r19_m2_pairs = [
            (
                "These three gaps that make scores unreliable limit model fit.",
                "This gap that makes scores unreliable limits model fit.",
            ),
            (
                "These three gaps that make thresholds equal constrain model fit.",
                "This gap that makes thresholds equal constrains model fit.",
            ),
            (
                "These three gaps that make fit worse limit test use.",
                "This gap that makes fit worse limits test use.",
            ),
            (
                "These three gaps that make it difficult to compare groups limit model fit.",
                "This gap that makes it difficult to compare groups limits model fit.",
            ),
            (
                "These three gaps that make them hard to compare limit model fit.",
                "This gap that makes them hard to compare limits model fit.",
            ),
            (
                "These three gaps that help clarify invariance limit model fit.",
                "This gap that helps clarify invariance limits model fit.",
            ),
            (
                "These three gaps that limit fit shape model selection.",
                "This gap that limits fit shapes model selection.",
            ),
            (
                "These three gaps that limit fit shape support for invariance.",
                "This gap that limits fit shapes support for invariance.",
            ),
            (
                "These three gaps that obscure DIF weaken score use.",
                "This gap that obscures DIF weakens score use.",
            ),
            (
                "These three gaps that the subject matter requires motivate our study.",
                "This gap that the subject matter requires motivates our study.",
            ),
            (
                "These three gaps that subject matter shapes motivate our study.",
                "This gap that subject matter shapes motivates our study.",
            ),
        ]
        for inp_s, exp_s in r19_m2_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                lead_s + inp_s, str(folder), results=res
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res
            )
            assert o1 == o2
            assert o1.split("untested. ", 1)[1] == exp_s

        # R19-S1: Rather than / Instead of / Without / Before fitting the configural model & this study / the analysis
        for s_neg in (
            "Rather than fitting the configural model, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Instead of fitting the configural model, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} without fitting the configural model.",
            "Initial fit reaches CFI \\val{results.measurement_results.P3_cfa.fit.cfi} without fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} instead of fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} before fitting the configural model.",
            "After fitting the single-group model (CFI \\val{results.measurement_results.P3_cfa.fit.cfi}), this study estimates the configural model.",
            "Before fitting the configural model, the analysis fits a single-group model with CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg


def test_b71_diff_review_round_twenty_across_groups_caus_comp_bare_pl_np_obj_rel_pp_advs_neither_nor_and_cfg_gerunds(
    tmp_path: Path,
) -> None:
    """Round 20 diff-review regressions: R20-M1, R20-M2, and R20-S1."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r20_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)
        lead_s = "Three gaps follow from this review. First, ordinal DIF is untested. "

        # Round 20 Must-one: across groups/countries PPs, causative/resultative adjs, plural bare-NP heads, obj-rel PPs & catenatives
        r20_m1_pairs = [
            (
                "These three gaps that make scores biased limit model fit.",
                "This gap that makes scores biased limits model fit.",
            ),
            (
                "These three gaps that make estimates inaccurate limit model fit.",
                "This gap that makes estimates inaccurate limits model fit.",
            ),
            (
                "These three gaps that make inferences misleading limit model fit.",
                "This gap that makes inferences misleading limits model fit.",
            ),
            (
                "These three gaps that make comparisons inadequate limit model fit.",
                "This gap that makes comparisons inadequate limits model fit.",
            ),
            (
                "These three gaps that make estimates imprecise limit test use.",
                "This gap that makes estimates imprecise limits test use.",
            ),
            (
                "These three gaps that make scores poor limit model fit.",
                "This gap that makes scores poor limits model fit.",
            ),
            (
                "These three gaps that make the estimates inaccurate limit model fit.",
                "This gap that makes the estimates inaccurate limits model fit.",
            ),
            (
                "These three gaps that make model fit poor impair score use.",
                "This gap that makes model fit poor impairs score use.",
            ),
            (
                "These three gaps that render scores biased limit model fit.",
                "This gap that renders scores biased limits model fit.",
            ),
            (
                "These three gaps that help researchers compare groups limit model fit.",
                "This gap that helps researchers compare groups limits model fit.",
            ),
            (
                "These three gaps that let researchers compare groups limit model fit.",
                "This gap that lets researchers compare groups limits model fit.",
            ),
            (
                "These three gaps that make researchers doubt fit limit score use.",
                "This gap that makes researchers doubt fit limits score use.",
            ),
            (
                "These three gaps that bias scores fail fit checks.",
                "This gap that biases scores fails fit checks.",
            ),
            (
                "These three gaps that make invariance hold across groups motivate our study.",
                "This gap that makes invariance hold across groups motivates our study.",
            ),
            (
                "These three gaps that let model parameters vary across groups motivate our study.",
                "This gap that lets model parameters vary across groups motivates our study.",
            ),
            (
                "These three gaps that help analysts test DIF across groups motivate our study.",
                "This gap that helps analysts test DIF across groups motivates our study.",
            ),
            (
                "These three gaps across groups motivate our study.",
                "This gap across groups motivates our study.",
            ),
            (
                "These three gaps that limit comparisons across groups motivate our study.",
                "This gap that limits comparisons across groups motivates our study.",
            ),
            (
                "These three gaps that make scores hard to compare across groups limit model fit.",
                "This gap that makes scores hard to compare across groups limits model fit.",
            ),
            (
                "These three gaps that make it hard to compare groups across countries limit model fit.",
                "This gap that makes it hard to compare groups across countries limits model fit.",
            ),
            (
                "These three gaps that help address DIF limit model fit.",
                "This gap that helps address DIF limits model fit.",
            ),
            (
                "These three gaps that help test invariance limit model fit.",
                "This gap that helps test invariance limits model fit.",
            ),
            (
                "These three gaps that help explain DIF limit model fit.",
                "This gap that helps explain DIF limits model fit.",
            ),
            (
                "These three gaps nonetheless motivate our study.",
                "This gap nonetheless motivates our study.",
            ),
            (
                "These three gaps indeed motivate our study.",
                "This gap indeed motivates our study.",
            ),
            (
                "These three gaps overall motivate our study.",
                "This gap overall motivates our study.",
            ),
            (
                "These three gaps that researchers in this field ignore motivate our study.",
                "This gap that researchers in this field ignore motivates our study.",
            ),
            (
                "These three gaps that most studies fail to address motivate our study.",
                "This gap that most studies fail to address motivates our study.",
            ),
            (
                "These three gaps that prior studies tend to ignore motivate our study.",
                "This gap that prior studies tend to ignore motivates our study.",
            ),
        ]
        for inp_s, exp_s in r20_m1_pairs:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                lead_s + inp_s, str(folder), results=res
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res
            )
            assert o1 == o2
            assert o1.split("untested. ", 1)[1] == exp_s

        # Round 20 Must-two: aligned non-ly adverbs across _rng_adv_tok & _subj_adv_strip_pat, plus neither ... nor
        r20_m2_pairs = [
            (
                "Missingness did indeed range from 23\\% to 24\\%.",
                "Missingness was roughly one quarter.",
            ),
            (
                "Missingness did not indeed range from 23\\% to 24\\%.",
                "Missingness was not roughly one quarter.",
            ),
            (
                "Missingness can perhaps range from 23\\% to 24\\%.",
                "Missingness can perhaps be roughly one quarter.",
            ),
            (
                "Missingness has thus ranged from 23\\% to 24\\%.",
                "Missingness has thus been roughly one quarter.",
            ),
            (
                "Missingness is here ranging from 23\\% to 24\\%.",
                "Missingness is here roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness perhaps ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness perhaps was roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness afterwards ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness afterwards was roughly one quarter.",
            ),
            (
                "Pre-exclusion missingness besides ranged from 23\\% to 24\\%.",
                "Pre-exclusion missingness besides was roughly one quarter.",
            ),
            (
                "Item missingness rates overall ranged from 23\\% to 24\\%.",
                "Item missingness rates overall were roughly one quarter.",
            ),
            (
                "Item missingness rates indeed ranged from 23\\% to 24\\%.",
                "Item missingness rates indeed were roughly one quarter.",
            ),
            (
                "Item missingness rates elsewhere ranged from 23\\% to 24\\%.",
                "Item missingness rates elsewhere were roughly one quarter.",
            ),
            (
                "Item missingness rates however ranged from 23\\% to 24\\%.",
                "Item missingness rates however were roughly one quarter.",
            ),
            (
                "Item missingness rates as well ranged from 23\\% to 24\\%.",
                "Item missingness rates as well were roughly one quarter.",
            ),
            (
                "Missingness rates can neither exceed one third nor range from 23\\% to 24\\%.",
                "Missingness rates can neither exceed one third nor be roughly one quarter.",
            ),
            (
                "Missingness rates did neither exceed one third nor range from 23\\% to 24\\%.",
                "Missingness rates did neither exceed one third nor were roughly one quarter.",
            ),
            (
                "Missingness rates did neither exceed one third nor ever range from 23\\% to 24\\%.",
                "Missingness rates did neither exceed one third nor were ever roughly one quarter.",
            ),
            (
                "Missingness rates did not exceed one third nor range from 23\\% to 24\\%.",
                "Missingness rates did not exceed one third nor were roughly one quarter.",
            ),
            (
                "Rarely did missingness indeed range from 23\\% to 24\\%.",
                "Rarely was missingness roughly one quarter.",
            ),
        ]
        for inp_s, exp_s in r20_m2_pairs:
            c_pre = released_facts.claim_number_conflict_findings(
                inp_s, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert len(c_pre) == 1
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                inp_s, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == exp_s
            c_post = released_facts.claim_number_conflict_findings(
                o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            assert c_post == []

        # Round 20 Should-one: post-verbal comparative prepositions + gerunds before the configural model
        for s_neg in (
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} in contrast to fitting the configural model.",
            "Initial fit reaches CFI \\val{results.measurement_results.P3_cfa.fit.cfi} in contrast to fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} compared with fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} versus fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} beyond fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} apart from fitting the configural model.",
            "Single-level estimation yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} aside from fitting the configural model.",
        ):
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg


def test_b71_diff_review_round_twenty_one_sent_flat_tail_multi_backref_and_long_comments(
    tmp_path: Path,
) -> None:
    """Round 21 diff-review regression: R21-M1 (sent_flat_tail across multi-backref sentences & long comments)."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r21_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)

        r21_cases = [
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\n\n"
                "Across studies of these three gaps and reviews of these three gaps, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested.\n\n"
                "Across studies of this gap and reviews of this gap, this gap motivates our study.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\n\n"
                "In studies of these three gaps and reviews of these three gaps, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested.\n\n"
                "In studies of this gap and reviews of this gap, this gap motivates our study.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. "
                "Together, these three gaps matter, and these three gaps persist.",
                "One gap follows from this review. Ordinal DIF is untested. "
                "This gap matters, and this gap persists.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested. "
                "Together, both gaps matter, and both gaps persist.",
                "One gap follows from this review. Ordinal DIF is untested. "
                "This gap matters, and this gap persists.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested. "
                "Taken together, both gaps hurt, and both gaps persist.",
                "One gap follows from this review. Ordinal DIF is untested. "
                "This gap hurts, and this gap persists.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. "
                "Jointly, these three gaps apply, and these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. "
                "This gap applies, and this gap motivates our study.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\n% "
                + ("comment " * 40)
                + "\nHowever, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested.\n% "
                + ("comment " * 40)
                + "\nHowever, this gap motivates our study.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps % "
                + ("comment " * 70)
                + "\nmotivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. This gap % "
                + ("comment " * 70)
                + "\nmotivates our study.",
            ),
        ]
        for s_in, s_exp in r21_cases:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp

        s_as_well = "Missingness rates can as well range from 23\\% to 24\\%."
        assert (
            len(
                released_facts.claim_number_conflict_findings(
                    s_as_well, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
            )
            == 1
        )
        o_aw, _ = prose_checks.repair_reader_prose_artifacts(
            s_as_well, str(folder), results=res, data_report=dr, spec=spec
        )
        assert o_aw == "Missingness rates can as well be roughly one quarter."
        assert (
            released_facts.claim_number_conflict_findings(
                o_aw, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )


def test_b71_diff_review_round_twenty_two_abbr_decimal_val_clause_sent_mask_and_jf_clustering(
    tmp_path: Path,
) -> None:
    """R22-M1 and R22-S1: non-terminal dots/colons in val/ref/decimals/abbreviations across backrefs, B71 issues, and journal_format."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r22_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)
        neg_cases = [
            "According to \\textcite{smith2020} (e.g., p. 12), missingness ranged from 23\\% to 24\\%.",
            "Non-administration occurs. According to \\textcite{oecd2023} (p. 45), the student questionnaire administered a six-item scale to the national sample.",
            "Non-administration occurs. It is unclear whether (e.g., due to routing) the student questionnaire administered a six-item scale to the national sample.",
            "Non-administration occurs. A routing rule might (e.g., in U.S. Grade 8; p. 12) mean these items were administered to this sample.",
            "The question is whether DIF is large (e.g., > .02). Loadings suggest it is not.",
            "The question is whether DIF is large in the U.S.\n\nLoadings suggest it is not.",
        ]
        for s_neg in neg_cases:
            assert (
                released_facts.claim_number_conflict_findings(
                    s_neg, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            o_neg, _ = prose_checks.repair_reader_prose_artifacts(
                s_neg, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o_neg == s_neg

        pos_pairs = [
            (
                "Two limitations follow from this review. First, ordinal DIF is untested. Item A and Item B exceed .85 in loading, so this analysis covers both.",
                "One limitation follows from this review. Ordinal DIF is untested. Item A and Item B exceed .85 in loading, so this analysis covers both.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. When CFI reaches \\val{results.measurement_results.P3_cfa.fit.cfi}, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. When CFI reaches \\val{results.measurement_results.P3_cfa.fit.cfi}, this gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. In Table~\\ref{tab:dif}, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. In Table~\\ref{tab:dif}, this gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. When RMSEA exceeds .08, these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. When RMSEA exceeds .08, this gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. In U.S. samples (e.g., Smith, 2020; p. 12), these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. In U.S. samples (e.g., Smith, 2020; p. 12), this gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow in U.S. studies. First, ordinal DIF is untested. Because Smith et al. \\cite{smith2020} omit DIF, these three gaps motivate our study.",
                "One gap follows in U.S. studies. Ordinal DIF is untested. Because Smith et al. \\cite{smith2020} omit DIF, this gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow in the U.S. First, ordinal DIF is untested. Together, these three gaps matter, and these three gaps persist.",
                "One gap follows in the U.S. Ordinal DIF is untested. This gap matters, and this gap persists.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in U.S. studies exceed .08 and motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. This gap in U.S. studies exceeds .08 and motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Sampling error (p. 5), attrition (p. 6), and these three gaps motivate our study.",
                "One gap follows from this review. Ordinal DIF is untested. Sampling error (p. 5), attrition (p. 6), and this gap motivate our study.",
                False,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high in the U.S. Pre-exclusion missingness ranged from 23\\% to 24\\%.",
                "According to \\textcite{smith2020}, missingness was high in the U.S. Pre-exclusion missingness was roughly one quarter.",
                True,
            ),
            (
                "Rates in the U.S. did not range from 23\\% to 24\\%.",
                "Rates in the U.S. were not roughly one quarter.",
                True,
            ),
            (
                "Rates did not exceed .30 and range from 23\\% to 24\\%.",
                "Rates did not exceed .30 and were not roughly one quarter.",
                True,
            ),
            (
                "Never did U.S. rates range from 23\\% to 24\\%.",
                "Never were U.S. rates roughly one quarter.",
                True,
            ),
            (
                "The configural model in U.S. data yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "The single-group ordinal model in U.S. data yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                True,
            ),
            (
                "The configural model (e.g., one-factor WLSMV) yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "The single-group ordinal model (e.g., one-factor WLSMV) yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                True,
            ),
            (
                "RMSEA is \\val{results.measurement_results.P3_cfa.fit.rmsea} and CFI is \\val{results.measurement_results.P3_cfa.fit.cfi} (e.g., Tab. 2), so exact fit fails while approximate fit passes.",
                "RMSEA is \\val{results.measurement_results.P3_cfa.fit.rmsea} and CFI is \\val{results.measurement_results.P3_cfa.fit.cfi} (e.g., Tab. 2), so the RMSEA criterion fails while comparative fit passes.",
                True,
            ),
            (
                "Because routing is possible, non-administration occurs. The student questionnaire administered a six-item scale to the U.S. sample.",
                "Because routing is possible, non-administration occurs. The student questionnaire fielded a six-item scale in the U.S. sample.",
                True,
            ),
        ]
        for s_in, s_exp, has_cf in pos_pairs:
            if has_cf:
                assert (
                    len(
                        released_facts.claim_number_conflict_findings(
                            s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                        )
                    )
                    == 1
                )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. The school identifier (e.g., SCH_ID) is not modeled.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. The school identifier (with ICC = .15) is not modeled.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We treat U.S. students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nWe do not model weights in the U.S. Single-level estimation is used.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nBecause clustering is not available (e.g., school IDs omitted), single-level estimation is used.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nEstimation uses WLSMV (not multilevel; treating students as independent).\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We do not use (e.g., in U.S. PISA) independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We reject (cf. Raudenbush, 2002; Smith, 2020) independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We reject (at ICC = .15) independent observations.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_twenty_three_us_end_macros_wrapped_parens_tail_bmask_and_jf_unwrap(
    tmp_path: Path,
) -> None:
    """R23-M1 and R23-S1: sentence-final U.S./et al. before macros, wrapped parens, tail_bmask, parens before range, and JF macro unwrapping."""
    from src import invariants

    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r23_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)

        r23_prose_cases = [
            (
                "According to \\textcite{smith2020}, missingness in the U.S. \\parencite{oecd2023} ranged from 23\\% to 24\\%.",
                0,
                "According to \\textcite{smith2020}, missingness in the U.S. \\parencite{oecd2023} ranged from 23\\% to 24\\%.",
                False,
            ),
            (
                "Pre-exclusion missingness ranged from 23\\% to 24\\% in the U.S. \\textcite{oecd2023} documented the routing design.",
                1,
                "Pre-exclusion missingness was roughly one quarter in the U.S. \\textcite{oecd2023} documented the routing design.",
                True,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\emph{Pre-exclusion} missingness ranged from 23\\% to 24\\%.",
                1,
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\emph{Pre-exclusion} missingness was roughly one quarter.",
                True,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\Cref{tab:desc} shows pre-exclusion missingness ranged from 23\\% to 24\\%.",
                1,
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\Cref{tab:desc} shows pre-exclusion missingness was roughly one quarter.",
                True,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\parencite{oecd2023}. Pre-exclusion missingness ranged from 23\\% to 24\\%.",
                1,
                "According to \\textcite{smith2020}, missingness was high in the U.S. \\parencite{oecd2023}. Pre-exclusion missingness was roughly one quarter.",
                True,
            ),
            (
                "Because routing is possible, non-administration occurs. The student questionnaire administered a six-item scale to the national sample in the U.S. \\textcite{oecd2023} documented the framework.",
                1,
                "Because routing is possible, non-administration occurs. The student questionnaire fielded a six-item scale in the national sample in the U.S. \\textcite{oecd2023} documented the framework.",
                True,
            ),
            (
                "Non-administration occurs. It is unclear whether routing applied in the U.S. \\emph{Here}, the student questionnaire administered a six-item scale to the national sample.",
                1,
                "Non-administration occurs. It is unclear whether routing applied in the U.S. \\emph{Here}, the student questionnaire fielded a six-item scale in the national sample.",
                True,
            ),
            (
                "The question is whether DIF holds in the U.S. \\textcite{smith2020} tested invariance across cohorts. Loadings suggest it is not.",
                1,
                "The question is whether DIF holds in the U.S. \\textcite{smith2020} tested invariance across cohorts. Loadings suggest that the departure remains limited in practical magnitude.",
                True,
            ),
            (
                "Scalar invariance across groups held in the U.S. \\emph{Here}, the configural model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                1,
                "Scalar invariance across groups held in the U.S. \\emph{Here}, the single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                True,
            ),
            (
                "Three gaps follow in the U.S. First, ordinal DIF is untested. \\textcite{smith2020} noted these three gaps motivate our study.",
                0,
                "One gap follows in the U.S. Ordinal DIF is untested. \\textcite{smith2020} noted this gap motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\nIn U.S. samples (e.g.,\nSmith, 2020; p. 12), these three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested.\nIn U.S. samples (e.g.,\nSmith, 2020; p. 12), this gap motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\nIn U.S. samples (e.g.,\np. 12), these three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested.\nIn U.S. samples (e.g.,\np. 12), this gap motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested.\nThese three gaps exceed .08 (e.g.,\nSmith, 2020; p. 12) and motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested.\nThis gap exceeds .08 (e.g.,\nSmith, 2020; p. 12) and motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in the U.S. motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap in the U.S. motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps \\parencite{smith2020} motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap \\parencite{smith2020} motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps \\parencite{smith2020}, which remain untested, motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap \\parencite{smith2020}, which remains untested, motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps (e.g., in U.S. studies) motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap (e.g., in U.S. studies) motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that U.S. studies ignore motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that U.S. studies ignore motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that remain in U.S. studies motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that remains in U.S. studies motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that researchers in U.S. studies ignore motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that researchers in U.S. studies ignore motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that exceed .08 motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that exceeds .08 motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. U.S. sampling error, attrition, and these three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. U.S. sampling error, attrition, and this gap motivate our study.",
                True,
            ),
            (
                "Rates did not exceed .30 (e.g.,\nin Cohort A; see note) and range from 23\\% to 24\\%.",
                1,
                "Rates did not exceed .30 (e.g.,\nin Cohort A; see note) and were not roughly one quarter.",
                True,
            ),
            (
                "Rates did not (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates were not (e.g., in U.S. PISA) roughly one quarter.",
                True,
            ),
            (
                "Rates did not, however, range from 23\\% to 24\\%.",
                1,
                "Rates were not, however, roughly one quarter.",
                True,
            ),
            (
                "Rates may (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates may (e.g., in U.S. PISA) be roughly one quarter.",
                True,
            ),
            (
                "Rates may, however, range from 23\\% to 24\\%.",
                1,
                "Rates may, however, be roughly one quarter.",
                True,
            ),
        ]
        for s_in, exp_cf, s_exp, check_inv in r23_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We reject (cf. Raudenbush, 2002;\nSmith, 2020) independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nWe reject sampling weights in the U.S. \\textcite{smith2020} notes single-level estimation is used here.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nWe reject sampling weights in the U.S. \\emph{Single-level} estimation is used here.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in the U.S. are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in the U.S. (e.g., Grade 8) are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_twenty_four_emph_quote_us_rel_asides_pp_mod_do_adv_and_jf_autocite(
    tmp_path: Path,
) -> None:
    """R24-M1 and R24-S1: closing braces/quotes on U.S./et al., relative-clause asides, post_pp_re mod2, do_p3/hedges, and JF autocite/multi-bracket."""
    from src import invariants

    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    folder = tmp_path / "r24_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)

        r24_prose_cases = [
            (
                "According to \\textcite{smith2020}, missingness \\emph{in the U.S.} ranged from 23\\% to 24\\%.",
                0,
                "According to \\textcite{smith2020}, missingness \\emph{in the U.S.} ranged from 23\\% to 24\\%.",
                False,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high \\emph{in the U.S.} Pre-exclusion missingness ranged from 23\\% to 24\\%.",
                1,
                "According to \\textcite{smith2020}, missingness was high \\emph{in the U.S.} Pre-exclusion missingness was roughly one quarter.",
                True,
            ),
            (
                "According to \\textcite{smith2020}, missingness in the ``U.S.'' ranged from 23\\% to 24\\%.",
                0,
                "According to \\textcite{smith2020}, missingness in the ``U.S.'' ranged from 23\\% to 24\\%.",
                False,
            ),
            (
                "According to \\textcite{smith2020}, missingness was high in the ``U.S.'' Pre-exclusion missingness ranged from 23\\% to 24\\%.",
                1,
                "According to \\textcite{smith2020}, missingness was high in the ``U.S.'' Pre-exclusion missingness was roughly one quarter.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that remain open (e.g., in U.S. PISA) motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that remains open (e.g., in U.S. PISA) motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps that exceed .08 (e.g., in U.S. PISA) motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that exceeds .08 (e.g., in U.S. PISA) motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in the literature \\parencite{smith2020}, which remain open, motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap in the literature \\parencite{smith2020}, which remains open, motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in the U.S. (e.g., Grade 8) that remain open motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap in the U.S. (e.g., Grade 8) that remains open motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps prior studies ignore \\parencite{smith2020} motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap prior studies ignore \\parencite{smith2020} motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in the literature prior studies ignore motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap in the literature prior studies ignore motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps in the literature prior studies ignore \\parencite{smith2020} motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap in the literature prior studies ignore \\parencite{smith2020} motivates our study.",
                True,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps, which prior studies ignore \\parencite{smith2020}, motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap, which prior studies ignore \\parencite{smith2020}, motivates our study.",
                True,
            ),
            (
                "Rates did not even (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates were not even (e.g., in U.S. PISA) roughly one quarter.",
                True,
            ),
            (
                "Rates did not generally (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates were not generally (e.g., in U.S. PISA) roughly one quarter.",
                True,
            ),
            (
                "Rates may, generally, range from 23\\% to 24\\%.",
                1,
                "Rates may, generally, be roughly one quarter.",
                True,
            ),
            (
                "Rates may, roughly, range from 23\\% to 24\\%.",
                1,
                "Rates may, roughly, be one quarter.",
                True,
            ),
            (
                "Rates may roughly (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates may roughly (e.g., in U.S. PISA) be one quarter.",
                True,
            ),
            (
                "Pre-exclusion missingness roughly (e.g., in U.S. PISA) ranged from 23\\% to 24\\%.",
                1,
                "Pre-exclusion missingness roughly (e.g., in U.S. PISA) was one quarter.",
                True,
            ),
        ]
        for s_in, exp_cf, s_exp, check_inv in r24_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We reject in the U.S. \\autocite{oecd2023} single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in the U.S. \\autocite{oecd2023} are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students \\parencite[see][p.~12]{oecd2023} are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nWe reject sampling weights in the U.S. \\Autocite{smith2020} notes single-level estimation is used here.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nWe reject sampling weights \\emph{in the U.S.} Single-level estimation is used here.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We reject \\emph{in the U.S.} single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_twenty_five_redos_stranded_quotes_braces_spec_cap_bare_from_and_battery_an(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 25 item one (part i): linear-time apostrophe run after U.S. / et al.
        t0 = time.perf_counter()
        ap_str = "U.S." + ("'" * 5000) + "X"
        _ = prose_checks._b71_sent_mask(ap_str)
        _ = journal_format.check_journal_format(f"\\section{{Method}}\n{ap_str}\n\\section{{Results}}\nY.")
        assert (time.perf_counter() - t0) < 0.08

        # Round 25 item one (part ii): linear-time 30 KB unclosed non-restrictive relative + long \parencite
        t1 = time.perf_counter()
        rel_unit = "These three gaps, which remain open \\parencite{" + ("a," * 240) + "} motivate our study. "
        rel_30kb = ("Three gaps follow from this review. First, ordinal DIF is untested. " + (rel_unit * 55))[:30500]
        _ = prose_checks.repair_reader_prose_artifacts(
            rel_30kb, str(folder), results=res, data_report=dr, spec=spec
        )
        assert (time.perf_counter() - t1) < 0.30

        # Round 25 item four: preserve valid 'an' before unchanged numeral / initialism modifiers
        v_in = "We fit an 8-item measurement battery and an SEM analytic battery alongside an analytic battery."
        v_out, v_rec = prose_checks.repair_pipeline_vocabulary(v_in)
        assert v_out == "We fit an 8-item measurement analysis set and an SEM set of analyses alongside a set of analyses."
        assert v_rec["survivors"] == []
        v_out2, _ = prose_checks.repair_pipeline_vocabulary(v_out)
        assert v_out2 == v_out

        r25_prose_cases = [
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps, which remain open \\cite{a,\nb}, motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap, which remains open \\cite{a,\nb}, motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested \\emph{in the U.S.} These three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested \\emph{in the U.S.} This gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested in the ``U.S.'' These three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested in the ``U.S.'' This gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested \\emph{in the U.S.} Together, these three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested \\emph{in the U.S.} This gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps \\parencite{smith2020}, however, motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap \\parencite{smith2020}, however, motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. These three gaps (e.g., in U.S. PISA) jointly can bias estimates.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap (e.g., in U.S. PISA) can bias estimates.",
                False,
            ),
            (
                "Invariance held \\emph{in the U.S.} Whereas the configural model stratifies by group, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                0,
                "Invariance held \\emph{in the U.S.} Whereas the configural model stratifies by group, the single-group model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                False,
            ),
            (
                "Is DIF large in the U.S.?\n\nLoadings suggest it is not.",
                0,
                "Is DIF large in the U.S.?\n\nLoadings suggest it is not.",
                False,
            ),
            (
                "Is DIF large \\emph{in the U.S.}? Loadings suggest it is not.",
                0,
                "Is DIF large \\emph{in the U.S.}? Loadings suggest it is not.",
                False,
            ),
            (
                "Prior work studied anxiety. Roughly 23--24\\% of records were excluded.",
                1,
                "Prior work studied anxiety. Roughly one quarter of records were excluded.",
                True,
            ),
            (
                "23--24\\% of records were excluded.",
                1,
                "Roughly one quarter of records were excluded.",
                True,
            ),
            (
                "Missingness was high \\emph{in the U.S.} Rarely did rates range from 23\\% to 24\\%.",
                1,
                "Missingness was high \\emph{in the U.S.} Rarely were rates roughly one quarter.",
                True,
            ),
            (
                "From 23\\% to 24\\% of records were excluded.",
                1,
                "Roughly one quarter of records were excluded.",
                True,
            ),
            (
                "We excluded from 23\\% to 24\\% of records.",
                1,
                "We excluded roughly one quarter of records.",
                True,
            ),
            (
                "Item missingness from 23\\% to 24\\% motivated full-information estimation.",
                1,
                "Item missingness of roughly one quarter motivated full-information estimation.",
                True,
            ),
            (
                "Rates may, roughly, (e.g., in U.S. PISA) range from 23\\% to 24\\%.",
                1,
                "Rates may, roughly, (e.g., in U.S. PISA) be one quarter.",
                True,
            ),
        ]
        for s_in, exp_cf, s_exp, check_inv in r25_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        code_k = "JF_METHOD_NO_CLUSTERING"
        jf_q = journal_format.check_journal_format(
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV in the ``U.S.'' Without weights, we assume independent observations.\n\\section{Results}\nX."
        )
        assert code_k not in jf_q.codes


def test_b71_diff_review_round_twenty_six_redos_skip_at_mask_cfg_uncomma_partitives_hedges_jf_paren_and_ellipsis(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}

    with _activate(tmp_path) as folder:
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # Round 26 item one: possessive single-soft-wrap & unit-tail whitespace (< 0.12s on 30 KB spaces) + no \n\n bleed
        t0 = time.perf_counter()
        assert prose_checks._b71_sent_mask("Fig." + (" " * 25000) + "X").startswith("Fig.")
        assert prose_checks._b71_sent_mask("p." + (" " * 25000) + "X").startswith("p.")
        assert prose_checks._b71_sent_mask("U.S." + (" " * 25000) + "X").startswith("UdS.")
        _ = journal_format.check_journal_format("\\section{Method}\nU.S." + (" " * 25000) + "X\n\\section{Results}\nY.")
        _ = prose_checks.b71_spec_echo_pct_issues(
            "Rates were 23\\% and 24" + (" " * 25000) + "X.",
            results=res,
            data_report=dr,
            spec=spec,
        )
        assert (time.perf_counter() - t0) < 0.25
        assert prose_checks._b71_sent_mask("See Appendix p.\n\n3 gaps follow.") == "See Appendix p.\n\n3 gaps follow."

        # Round 26 item two: skip-span '@' masking never deletes \cite / \parencite / \val macros
        for v_in, must_keep in [
            ("We adapt a \\cite{smith2020} measurement battery for this sample.", "\\cite{smith2020}"),
            ("We fit a six-item \\parencite{smith2020} measurement battery here.", "\\parencite{smith2020}"),
            ("We report the \\val{data_report.analytic_n} measurement batteries.", "\\val{data_report.analytic_n}"),
            ("This study estimates the full \\parencite{smith2020} battery on the sample.", "\\parencite{smith2020}"),
        ]:
            v_out, _ = prose_checks.repair_pipeline_vocabulary(v_in)
            assert must_keep in v_out
            assert "  " not in v_out

        # Round 26 item two (comment inside battery mods normalized to single space):
        v_cmt_out, v_cmt_rec = prose_checks.repair_pipeline_vocabulary(
            "We fit a six-item % inline comment\nmeasurement battery here."
        )
        assert v_cmt_out == "We fit a six-item measurement analysis set here."
        assert v_cmt_rec["survivors"] == []

        r26_prose_cases = [
            (
                "Across the 24 \\val{data_report.missingness_summary.IT_A.pct_missing}\\% strata, attrition varied.",
                0,
                "Across the 24 \\val{data_report.missingness_summary.IT_A.pct_missing}\\% strata, attrition varied.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} while the configural model is estimated across groups.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} while the configural model is estimated across groups.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} (whereas the configural model stratifies across groups).",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} (whereas the configural model stratifies across groups).",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} --- the configural model instead stratifies across groups.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} --- the configural model instead stratifies across groups.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}, where the configural model stratifies across groups.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}, where the configural model stratifies across groups.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} while the configural model stratifies by gender.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} while the configural model stratifies by gender.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} alongside the configural model across groups.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} alongside the configural model across groups.",
                False,
            ),
            (
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} accompanying the configural model across groups.",
                0,
                "The single-group ordinal model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} accompanying the configural model across groups.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. This study addresses all three of them by fitting WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This study addresses this gap by fitting WLSMV.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. This study addresses all three jointly.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This study addresses this gap.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. This study addresses all three together with missingness.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This study addresses this gap together with missingness.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. All of the three gaps motivate our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Each of the three gaps motivates our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap motivates our study.",
                False,
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Addressing even one of the three gaps requires WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Addressing even this gap requires WLSMV.",
                False,
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested. Neither of the two gaps is minor.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Neither of the two gaps is minor.",
                False,
            ),
            (
                "Nearly 23--24\\% of records were excluded.",
                1,
                "Roughly one quarter of records were excluded.",
                True,
            ),
            (
                "Almost 23--24\\% of records were excluded.",
                1,
                "Roughly one quarter of records were excluded.",
                True,
            ),
            (
                "Item missingness was between nearly 23\\% and 24\\%.",
                1,
                "Item missingness was roughly one quarter.",
                True,
            ),
            (
                "Rates were, roughly, 23--24\\%.",
                1,
                "Rates were, roughly, one quarter.",
                True,
            ),
            (
                "Rates were roughly (in U.S. PISA) 23--24\\%.",
                1,
                "Rates were roughly (in U.S. PISA) one quarter.",
                True,
            ),
            (
                "A central claim in the U.S. is that residual correlation distorts scoring.\n\nThe residual loadings and omega suggest it is not.",
                0,
                "A central claim in the U.S. is that residual correlation distorts scoring.\n\nThe residual loadings and omega suggest it is not.",
                False,
            ),
        ]
        for s_in, exp_cf, s_exp, check_inv in r26_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nOur model (without school random effects) treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nThe ordinal CFA (unlike multilevel modeling) treats observations as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nThe survey model (where weights are not used) treats observations as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nOur model (without clustered standard errors) treats observations as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We (do not) treat observations as independent.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_twenty_seven_dif_reconcil_srel_3sg_battery_nn_math_text_split_p_redos_cfg_admin_and_ctt(
    tmp_path: Path,
) -> None:
    """Round 27 diff-review regressions: M1..M5, S1..S2, and C1."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
    ents = numbers.inventory(res, dr)

    folder = tmp_path / "r27_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # M3: battery vocabulary preserves \n\n paragraph breaks & skips administered instruments
        for b_in, b_exp in [
            (
                "See Section 2\n\nOrdinal measurement batteries are tested here.",
                "See Section 2\n\nOrdinal measurement analysis sets are tested here.",
            ),
            (
                "We describe the\n\nfull battery here.",
                "We describe the full set of analyses here."
                if False
                else "We describe the\n\nfull battery here.",
            ),
            (
                "We describe the\nfull battery here.",
                "We describe the full set of analyses here.",
            ),
            (
                "Prior studies administered brief psychometric batteries to students.",
                "Prior studies administered brief psychometric batteries to students.",
            ),
            (
                "Schools administered six-item measurement batteries in Grade 8.",
                "Schools administered six-item measurement batteries in Grade 8.",
            ),
        ]:
            v1, _ = prose_checks.repair_pipeline_vocabulary(b_in)
            v2, _ = prose_checks.repair_pipeline_vocabulary(v1)
            assert v1 == v2
            assert v1 == b_exp

        # M4: \text{... $p < \val{...}$ ...} inside math mode + split math delimiters + "p-value below \val{...}"
        for p_in, p_exp in [
            (
                "$\\chi^2 = 88.2 \\text{ (with $p < \\val{results.measurement_results.P3_cfa.fit.pvalue}$)}$",
                "$\\chi^2 = 88.2 \\text{ (with $p < .001$)}$",
            ),
            (
                "The model chi-square was 818.13, with $p <$ \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "The model chi-square was 818.13, with $p < .001$.",
            ),
            (
                "The model chi-square was 818.13, with $p =$ \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "The model chi-square was 818.13, with $p < .001$.",
            ),
            (
                "The model chi-square was 818.13, with p $< \\val{results.measurement_results.P3_cfa.fit.pvalue}$.",
                "The model chi-square was 818.13, with $p < .001$.",
            ),
            (
                "The model chi-square was 818.13, with $p$ $< \\val{results.measurement_results.P3_cfa.fit.pvalue}$.",
                "The model chi-square was 818.13, with $p < .001$.",
            ),
            (
                "The failure-anxiety item had an overall p-value below \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "The failure-anxiety item had an overall p-value below $.001$.",
            ),
        ]:
            n1, _ = numbers.normalize_tex_units(p_in, ents)
            n2, _ = numbers.normalize_tex_units(n1, ents)
            assert n1 == n2
            assert n1 == p_exp

        # M5: 30 KB bounded-time guards on repeated 'question ' before ellipsis & unclosed \begin{tabular}
        t_m5 = time.perf_counter()
        q_blob = ("question " * 3300) + ".\n\nLoadings suggest it is not."
        tab_blob = ("\\begin{tabular}{ll}\n24\\% measurement battery\n" * 680)[:30500]
        _ = prose_checks.repair_reader_prose_artifacts(q_blob, str(folder), results=res, data_report=dr, spec=spec)
        vt_out, _ = prose_checks.repair_pipeline_vocabulary(tab_blob)
        _ = prose_checks.repair_reader_prose_artifacts(vt_out, str(folder), results=res, data_report=dr, spec=spec)
        assert (time.perf_counter() - t_m5) < 0.35

        # M1, M2, S1, S2, C1 prose cases
        r27_prose_cases = [
            # M1: truthful DIF-vs-invariance reconciliations spared
            (
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} sparse-rest students were excluded, whereas \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students were already excluded from the invariance sample.",
                0,
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} sparse-rest students were excluded, whereas \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students were already excluded from the invariance sample.",
            ),
            (
                "The DIF sample is smaller than the invariance sample because it excludes \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} sparse-rest students in addition to the \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students already excluded.",
                0,
                "The DIF sample is smaller than the invariance sample because it excludes \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} sparse-rest students in addition to the \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students already excluded.",
            ),
            (
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students had sparse rest items; \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} students had missing gender.",
                0,
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students had sparse rest items; \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} students had missing gender.",
            ),
            (
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students failed the rest-item minimum (after \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students were dropped from the analytic sample).",
                0,
                "The DIF sample is smaller than the invariance sample because \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students failed the rest-item minimum (after \\val{results.measurement_results.P6_invariance.GRP_SEX.n_dropped_missing_group} missing-gender students were dropped from the analytic sample).",
            ),
            # M2: restrictive relative verb agreement under 3sg matrix verb & bare "One of" skipped
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Each of the three gaps that remain open motivates our study.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This gap that remains open motivates our study.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Addressing even one of the three gaps that remain open requires WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Addressing even this gap that remains open requires WLSMV.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Addressing these three gaps that remain open requires WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Addressing this gap that remains open requires WLSMV.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Evidence on these three gaps that remain open is scarce.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Evidence on this gap that remains open is scarce.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. Addressing these three gaps that narrow scales omit requires WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. Addressing this gap that narrow scales omit requires WLSMV.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested across gender. One of the three gaps concerns longitudinal attrition, while the others concern cross-sectional scoring.",
                0,
                "One gap follows from this review. Ordinal DIF is untested across gender. One of the three gaps concerns longitudinal attrition, while the others concern cross-sectional scoring.",
            ),
            # S1: ordinal / one-factor CFA alongside or coordinated with the configural model spared
            (
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} alongside the configural model across groups.",
                0,
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} alongside the configural model across groups.",
            ),
            (
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} and the configural model is reported in Table 2.",
                0,
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} and the configural model is reported in Table 2.",
            ),
            (
                "The configural model is reported in Table 2 and the ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                0,
                "The configural model is reported in Table 2 and the ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
            (
                "The one-factor WLSMV CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}, which motivates the configural model.",
                0,
                "The one-factor WLSMV CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi}, which motivates the configural model.",
            ),
            # S2: "in" vs "among" by target head noun & partial-sample "subset of" spared
            (
                "Routing occurred. The student questionnaire administered a six-item Mathematics Anxiety scale to the United States respondents.",
                1,
                "Routing occurred. The student questionnaire fielded a six-item Mathematics Anxiety scale among the United States respondents.",
            ),
            (
                "Routing occurred. In the student questionnaire, the six Mathematics Anxiety items were administered to the students.",
                1,
                "Routing occurred. In the student questionnaire, the six Mathematics Anxiety items were fielded among the students.",
            ),
            (
                "Routing occurred. We evaluate the six-item Mathematics Anxiety scale administered to the student questionnaire sample.",
                1,
                "Routing occurred. We evaluate the six-item Mathematics Anxiety scale fielded in the student questionnaire sample.",
            ),
            (
                "Because of booklet routing, the six items were administered to the subset of students assigned Form A.",
                0,
                "Because of booklet routing, the six items were administered to the subset of students assigned Form A.",
            ),
            # C1: cross-clause "from highest to lowest" does not flip ascending n_used range
            (
                "Item loadings run from highest to lowest, and item sample sizes ranged from \\val{results.measurement_results.P1_ctt.items.0.n_used} to \\val{results.measurement_results.P1_ctt.items.1.n_used} students.",
                1,
                "Item loadings run from highest to lowest, and item sample sizes ranged from \\val{results.measurement_results.P1_ctt.items.4.n_used} to \\val{results.measurement_results.P1_ctt.items.3.n_used} students.",
            ),
        ]
        for s_in, exp_cf, s_exp in r27_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )


def test_b71_diff_review_round_twenty_eight_prose_p_cop_prep_math_env_text_battery_inst_enum_cont_cfg_verdict_dif_overall_and_ellipsis_mask(
    tmp_path: Path,
) -> None:
    """Round 28 diff-review regressions: M1..M4, S1, and C1."""
    res = _demo_results()
    dr = _demo_data_report()
    spec = {"potential_limitations": "Pre-exclusion missingness ranged from 23% to 24% per item."}
    ents = numbers.inventory(res, dr)

    folder = tmp_path / "r28_active"
    with _activate(folder):
        ntex = _write_run_files(folder, res, dr, spec=spec)

        # M1: copula+preposition ("was below", "is less than", "was equal to"), plural "p-values", & \text{...} in equation/align*
        for p_in, p_exp in [
            (
                "The failure-anxiety item's overall p-value was below \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "The failure-anxiety item's overall p-value was below $.001$.",
            ),
            (
                "The chi-square p-value is less than \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "The chi-square p-value is below $.001$.",
            ),
            (
                "The overall p-value was equal to \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "The overall p-value was below $.001$.",
            ),
            (
                "Both items had overall p-values below \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "Both items had overall p-values below $.001$.",
            ),
            (
                "Both items had overall p-values of \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "Both items had overall p-values below $.001$.",
            ),
            (
                "Both overall p-values were below \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.p_overall}.",
                "Both overall p-values were below $.001$.",
            ),
            (
                "\\begin{equation}\\chi^2 = 88.2 \\text{ (with $p <$ \\val{results.measurement_results.P3_cfa.fit.pvalue})}\\end{equation}",
                "\\begin{equation}\\chi^2 = 88.2 \\text{ (with $p < .001$)}\\end{equation}",
            ),
            (
                "\\begin{align*}\\chi^2 &= 88.2 \\text{ (overall p-value of \\val{results.measurement_results.P3_cfa.fit.pvalue})}\\end{align*}",
                "\\begin{align*}\\chi^2 &= 88.2 \\text{ (overall p-value below $.001$)}\\end{align*}",
            ),
            (
                "\\begin{equation}\\chi^2 = 88.2 \\text{ (with p < \\val{results.measurement_results.P3_cfa.fit.pvalue})}\\end{equation}",
                "\\begin{equation}\\chi^2 = 88.2 \\text{ (with $p < .001$)}\\end{equation}",
            ),
        ]:
            n1, _ = numbers.normalize_tex_units(p_in, ents)
            n2, _ = numbers.normalize_tex_units(n1, ents)
            assert n1 == n2
            assert n1 == p_exp

        # M2: instrument-sense battery repair-vs-detector agreement (survivors == [] and findings == [])
        for inst_s in [
            "Prior studies administered brief psychometric batteries to students.",
            "Schools administered six-item measurement batteries in Grade 8.",
            "Six-item measurement batteries were administered in Grade 8.",
            "Students completed a brief psychometric battery.",
            "The survey includes a six-item ordinal battery of anxiety statements.",
        ]:
            v1, vrec = prose_checks.repair_pipeline_vocabulary(inst_s)
            v2, _ = prose_checks.repair_pipeline_vocabulary(v1)
            assert v1 == v2 == inst_s
            assert vrec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(v1, []) == []

        # M3, M4(a), S1, C1 prose cases
        r28_prose_cases = [
            # M3(a): post-verbal object backrefs conjugate restrictive relative verb before PP / conjunction
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. We address these three gaps that remain open by fitting WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. We address this gap that remains open by fitting WLSMV.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. This study closes these three gaps that limit group comparisons through WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. This study closes this gap that limits group comparisons through WLSMV.",
            ),
            (
                "Three gaps follow from this review. First, ordinal DIF is untested. We address these three gaps that narrow scales omit by fitting WLSMV.",
                0,
                "One gap follows from this review. Ordinal DIF is untested. We address this gap that narrow scales omit by fitting WLSMV.",
            ),
            # M3(b): intact multi-item enumerations (; second, The second gap, Another gap, \noindent Second,) spared
            (
                "Two gaps follow from this review. First, ordinal DIF is untested; second, longitudinal invariance is unexamined. These two gaps motivate our study.",
                0,
                "Two gaps follow from this review. First, ordinal DIF is untested; second, longitudinal invariance is unexamined. These two gaps motivate our study.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested. The second gap concerns longitudinal attrition.",
                0,
                "Two gaps follow from this review. First, ordinal DIF is untested. The second gap concerns longitudinal attrition.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\nAnother gap concerns longitudinal invariance.",
                0,
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\nAnother gap concerns longitudinal invariance.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\n\\noindent Second, longitudinal invariance is unexamined.",
                0,
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\n\\noindent Second, longitudinal invariance is unexamined.",
            ),
            # M4(a): ordinal/WLSMV CFA subject before P3_cfa + preceding / before we fit spared
            (
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} preceding the configural model across groups.",
                0,
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} preceding the configural model across groups.",
            ),
            (
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} preceding the configural model in Table 2.",
                0,
                "The ordinal CFA yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} preceding the configural model in Table 2.",
            ),
            (
                "The WLSMV model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} before we fit the configural model across groups.",
                0,
                "The WLSMV model yields CFI \\val{results.measurement_results.P3_cfa.fit.cfi} before we fit the configural model across groups.",
            ),
            # S1: "the overall test reaches \val{...rule.thresholds.p_overall}" gets $p < ...$
            (
                "An item is flagged when the overall test reaches \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall} and delta R2 is at least .02.",
                1,
                "An item is flagged when the overall test reaches $p < \\val{results.measurement_results.P5_dif.GRP_SEX.rule.thresholds.p_overall}$ and delta R2 is at least .02.",
            ),
            # C1: hyphenated citation key \parencite{be-2020} does not suppress dangling ellipsis repair
            (
                "Prior work examined residual covariance \\parencite{be-2020}. The residual loadings and omega suggest it is not.",
                1,
                "Prior work examined residual covariance \\parencite{be-2020}. The residual loadings and omega suggest that this residual covariance does not undermine single-factor scoring.",
            ),
        ]
        for s_in, exp_cf, s_exp in r28_prose_cases:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        s_in, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                    )
                )
                == exp_cf
            )
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr, spec=spec
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr, spec=spec
            )
            assert o1 == o2
            assert o1 == s_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o1, ntex, (), res, data_report=dr, output_dir=str(folder), spec=spec
                )
                == []
            )

        # M4(b): opposite fit_rule pass/fail verdict between P3_cfa and P6_invariance renames NP instead of rebinding
        res_vflip = json.loads(json.dumps(res))
        res_vflip["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][0]["fit"]["rmsea"] = 0.045
        ntex_vf = _write_run_files(folder, res_vflip, dr, spec=spec)
        s_vf = (
            "The configural CFA fails the RMSEA rule at "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misspecified baseline."
        )
        assert (
            len(
                released_facts.claim_number_conflict_findings(
                    s_vf, ntex_vf, (), res_vflip, data_report=dr, output_dir=str(folder), spec=spec
                )
            )
            == 1
        )
        o_vf1, _ = prose_checks.repair_reader_prose_artifacts(
            s_vf, str(folder), results=res_vflip, data_report=dr, spec=spec
        )
        o_vf2, _ = prose_checks.repair_reader_prose_artifacts(
            o_vf1, str(folder), results=res_vflip, data_report=dr, spec=spec
        )
        assert o_vf1 == o_vf2
        assert o_vf1 == (
            "The single-group ordinal CFA fails the RMSEA rule at "
            "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misspecified baseline."
        )
        assert (
            released_facts.claim_number_conflict_findings(
                o_vf1, ntex_vf, (), res_vflip, data_report=dr, output_dir=str(folder), spec=spec
            )
            == []
        )


def test_b71_diff_review_round_twenty_nine_multigroup_cfg_scope_spec_pct_math_det_bands_battery_np_enum_disc_coord_srel_cop_and_jf_prior(
    tmp_path: Path,
) -> None:
    """Round 29 diff-review regressions: M1..M4 and S1..S2."""
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    folder = tmp_path / "r29_active"
    with _activate(folder):
        # S1: preserve plural/subjunctive 'were'/'are' in _p_prose_val_gen
        for p_in, p_exp in [
            (
                "Both the uniform $p$-value and the overall $p$-value were \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "Both the uniform $p$-value and the overall $p$-value were below $.001$.",
            ),
            (
                "If the overall $p$-value were \\val{results.measurement_results.P3_cfa.fit.pvalue}, exact fit would fail.",
                "If the overall $p$-value were below $.001$, exact fit would fail.",
            ),
            (
                "Both the uniform $p$-value and the overall $p$-value are \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "Both the uniform $p$-value and the overall $p$-value are below $.001$.",
            ),
        ]:
            n1, _ = numbers.normalize_tex_units(p_in, ents)
            n2, _ = numbers.normalize_tex_units(n1, ents)
            assert n1 == n2 == p_exp

        # S2: JF_METHOD_NO_CLUSTERING rejects unrelated ', and missingness is not modeled' and prior-literature / critique subjects
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. The school identifier is recorded in the file, and missingness is not modeled.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{ref_a} treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Treating students within schools as independent understates standard errors.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. As summarized in \\Cref{tab:sample}, observations are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike prior studies that treated students as independent, our CFA treats observations as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # M3: long-NP instrument batteries + soft-wrapped hyphenated modifiers agree between repair & detector,
        # while pipeline 'battery' after an earlier clause's 'administered' is still rewritten cleanly
        for inst_s in [
            "The study used a self-report six-item classroom-level adolescent categorical battery.",
            "The study used a paper-and-pencil six-item classroom-level adolescent ordinal battery.",
            "The study used a computer-based six-item classroom-level adolescent measurement battery.",
            "Students completed a cross-sectional classroom-level secondary-school adolescent measurement battery.",
            "Schools used a standardized test cross-sectional classroom-level secondary-school adolescent diagnostic battery.",
            "The study used a self-\nreport ordinal battery.",
        ]:
            v1, vrec = prose_checks.repair_pipeline_vocabulary(inst_s)
            v2, _ = prose_checks.repair_pipeline_vocabulary(v1)
            assert v1 == v2 == inst_s
            assert vrec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(v1, []) == []

        pipe_after_admin = (
            "Although the cognitive items were administered in Grade 8, "
            "we run the full categorical measurement battery on the analytic sample."
        )
        vp1, vprec = prose_checks.repair_pipeline_vocabulary(pipe_after_admin)
        assert "we run the full categorical measurement analysis set on the analytic sample." in vp1
        assert vprec["survivors"] == []
        assert prose_checks.pipeline_vocabulary_findings(vp1, []) == []

        # M1: multi-group P6_invariance resolves clause-first (GRP_IMMIG vs GRP_SEX), never cross-binding SEX into IMMIG
        res_2g = copy.deepcopy(res)
        res_2g["measurement_results"]["P6_invariance"]["GRP_IMMIG"] = copy.deepcopy(
            res_2g["measurement_results"]["P6_invariance"]["GRP_SEX"]
        )
        res_2g["measurement_results"]["P6_invariance"]["GRP_IMMIG"]["steps"][0]["fit"]["cfi"] = 0.991
        dr_2g = copy.deepcopy(dr)
        dr_2g["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "GRP_IMMIG": {"registry_codebook_codes": {"1": "Immigrant background", "2": "Native-born"}},
        }
        ntex_2g = _write_run_files(folder, res_2g, dr_2g)
        for m1_in, m1_exp_sub in [
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Turning to immigrant background, the configural model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi}, before scalar invariance fails.",
                "Turning to immigrant background, the configural model reaches "
                "CFI = \\val{results.measurement_results.P6_invariance.GRP_IMMIG.steps.0.fit.cfi}, before scalar invariance fails.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas for immigrant respondents the configural model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi} before scalar invariance fails.",
                "whereas for immigrant respondents the configural model reaches "
                "CFI = \\val{results.measurement_results.P6_invariance.GRP_IMMIG.steps.0.fit.cfi} before scalar invariance fails.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        m1_in, ntex_2g, (), res_2g, data_report=dr_2g, output_dir=str(folder)
                    )
                )
                == 1
            )
            o_m1, _ = prose_checks.repair_reader_prose_artifacts(
                m1_in, str(folder), results=res_2g, data_report=dr_2g
            )
            assert m1_exp_sub in o_m1
            assert (
                released_facts.claim_number_conflict_findings(
                    o_m1, ntex_2g, (), res_2g, data_report=dr_2g, output_dir=str(folder)
                )
                == []
            )

        # M2: \(...\) / \ensuremath{...} wrappers, prenominal determiners, 'of' before nouns, and <8% small/modest bands
        spec_r29 = {
            "missing_high": 38.0,
            "missing_low": 23.0,
            "missing_mid": 24.0,
            "missing_fifth": 18.5,
            "small_drop": 3.1,
            "tiny_lo": 1.8,
            "tiny_hi": 3.2,
            "modest_drop": 6.2,
        }
        ntex_sp = _write_run_files(folder, res, dr, spec=spec_r29)
        for sp_in, sp_exp, check_inv in [
            (
                "Missingness was \\(24\\%\\) in the plan.",
                "Missingness was roughly one quarter in the plan.",
                True,
            ),
            (
                "Missingness was \\ensuremath{23\\%--24\\%} in the plan.",
                "Missingness was roughly one quarter in the plan.",
                True,
            ),
            (
                "In math mode \\(x = 24\\%\\) is an equation.",
                "In math mode \\(x = 24\\%\\) is an equation.",
                False,
            ),
            (
                "The 38\\% missingness rate motivates sensitivity checks.",
                "The substantial pre-exclusion missingness rate motivates sensitivity checks.",
                True,
            ),
            (
                "This 38\\% figure comes from the planning stage.",
                "This substantial pre-exclusion figure comes from the planning stage.",
                True,
            ),
            (
                "Items with 38\\% missingness require care.",
                "Items with a substantial pre-exclusion share of missingness require care.",
                True,
            ),
            (
                "Items with 24\\% missingness require care.",
                "Items with roughly one quarter of missingness require care.",
                True,
            ),
            (
                "The 23\\%--24\\% missingness rates motivate checks.",
                "The roughly one-quarter missingness rates motivate checks.",
                True,
            ),
            (
                "An 18.5\\% missingness rate motivates checks.",
                "A roughly one-fifth missingness rate motivates checks.",
                True,
            ),
            (
                "Only 3.1\\% of planned cases lacked a school code.",
                "Only a small pre-exclusion share of planned cases lacked a school code.",
                True,
            ),
            (
                "Item nonresponse ranged from 1.8\\% to 3.2\\% per item.",
                "Item nonresponse was a small pre-exclusion share per item.",
                True,
            ),
            (
                "About 6.2\\% of planned cases lacked a booklet code.",
                "A modest pre-exclusion share of planned cases lacked a booklet code.",
                True,
            ),
        ]:
            o_sp1, _ = prose_checks.repair_reader_prose_artifacts(
                sp_in, str(folder), results=res, data_report=dr, spec=spec_r29
            )
            o_sp2, _ = prose_checks.repair_reader_prose_artifacts(
                o_sp1, str(folder), results=res, data_report=dr, spec=spec_r29
            )
            assert o_sp1 == o_sp2 == sp_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o_sp1, ntex_sp, (), res, data_report=dr, output_dir=str(folder), spec=spec_r29
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o_sp1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        # M4: discourse/LaTeX-wrapped 2nd-item continuations spared, and coordinated subject-relative VPs conjugated cleanly
        for m4_in, m4_exp in [
            (
                "Two gaps follow from this review. First, ordinal DIF is untested. Moreover, a second gap concerns longitudinal invariance.",
                "Two gaps follow from this review. First, ordinal DIF is untested. Moreover, a second gap concerns longitudinal invariance.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\nIn addition, the second gap concerns longitudinal invariance.",
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\nIn addition, the second gap concerns longitudinal invariance.",
            ),
            (
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\n\\emph{Second}, longitudinal invariance is untested.",
                "Two gaps follow from this review. First, ordinal DIF is untested.\n\n\\emph{Second}, longitudinal invariance is untested.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and limit comparisons motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and limits comparisons motivates this study.",
            ),
            (
                "Three limitations qualify this. First, x.\n\nThese three limitations that remain unresolved and constrain causal claims warrant caution.",
                "One limitation qualifies this. X.\n\nThis limitation that remains unresolved and constrains causal claims warrants caution.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open and limit comparisons, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open and limits comparisons, motivates this study.",
            ),
        ]:
            o_m4_1, _ = prose_checks.repair_reader_prose_artifacts(
                m4_in, str(folder), results=res, data_report=dr
            )
            o_m4_2, _ = prose_checks.repair_reader_prose_artifacts(
                o_m4_1, str(folder), results=res, data_report=dr
            )
            assert o_m4_1 == o_m4_2 == m4_exp


def test_b71_diff_review_round_thirty_coord_srel_modal_past_spec_pct_paired_math_det_of_mod_battery_emph_comma_distinctive_group_kw_jf_prior_pp_and_equal(
    tmp_path: Path,
) -> None:
    """Round 30 diff-review regressions: M1..M4 and S1..S2."""
    res = _demo_results()
    dr = _demo_data_report()
    ents = numbers.inventory(res, dr)

    folder = tmp_path / "r30_active"
    with _activate(folder):
        # S2: plural 'equal' / 'equaled' on conjoined singular $p$-value subjects
        for p_in, p_exp in [
            (
                "Both the uniform $p$-value and the overall $p$-value equal \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "Both the uniform $p$-value and the overall $p$-value are below $.001$.",
            ),
            (
                "Both the uniform $p$-value and the overall $p$-value equaled \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "Both the uniform $p$-value and the overall $p$-value were below $.001$.",
            ),
            (
                "The overall $p$-value equals \\val{results.measurement_results.P3_cfa.fit.pvalue}.",
                "The overall $p$-value is below $.001$.",
            ),
        ]:
            n1, _ = numbers.normalize_tex_units(p_in, ents)
            n2, _ = numbers.normalize_tex_units(n1, ents)
            assert n1 == n2 == p_exp

        # S1: JF_METHOD_NO_CLUSTERING rejects 'In prior studies, ...', 'In \textcite{...}, ...', modal/adverbial critiques, and ', so ... is not modeled'
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In \\textcite{ref_a}, single-level estimation was used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Treating students within schools as independent can understate standard errors.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Treating students within schools as independent often understates standard errors.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. The school identifier is recorded in the file, so missingness is not modeled.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, schools were modeled, whereas students are treated as independent here.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # M1: coordinated second subject-relative VP preserves invariant modal/past verbs (rv2_raw)
        ntex_base = _write_run_files(folder, res, dr)
        for m1_in, m1_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and can bias estimates motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and can bias estimates motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and persisted across waves motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and persisted across waves motivates this study.",
            ),
        ]:
            o_m1_1, _ = prose_checks.repair_reader_prose_artifacts(
                m1_in, str(folder), results=res, data_report=dr
            )
            o_m1_2, _ = prose_checks.repair_reader_prose_artifacts(
                o_m1_1, str(folder), results=res, data_report=dr
            )
            assert o_m1_1 == o_m1_2 == m1_exp

        # M3: battery pipeline vs instrument separation across VP/comma boundaries + \emph{...} & soft-space compounds
        for pipe_in, pipe_sub in [
            (
                "Prior work analyzed self-report items and reports full categorical measurement batteries.",
                "and reports full categorical measurement analysis sets.",
            ),
            (
                "Unlike cognitive tests, full categorical measurement batteries evaluate invariance.",
                "Unlike cognitive tests, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "After students completed the survey, ordinal measurement batteries run in R.",
                "After students completed the survey, ordinal measurement analysis sets run in R.",
            ),
        ]:
            vp1, vprec = prose_checks.repair_pipeline_vocabulary(pipe_in)
            vp2, _ = prose_checks.repair_pipeline_vocabulary(vp1)
            assert vp1 == vp2
            assert pipe_sub in vp1
            assert vprec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp1, []) == []

        for inst_in in [
            "The study used a self-report \\emph{ordinal} battery.",
            "The study used a \\emph{self-report} ordinal battery.",
            "The study used a self\nreport ordinal battery.",
            "The study used a self-report, six-item ordinal battery.",
        ]:
            vi1, virec = prose_checks.repair_pipeline_vocabulary(inst_in)
            vi2, _ = prose_checks.repair_pipeline_vocabulary(vi1)
            assert vi1 == vi2 == inst_in
            assert virec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vi1, []) == []

        # M4: distinctive group keywords across shared 'GRP_*' prefixes and shared 'background' words
        res_m4 = copy.deepcopy(res)
        res_m4["measurement_results"]["P6_invariance"]["GRP_IMMIG"] = copy.deepcopy(
            res_m4["measurement_results"]["P6_invariance"]["GRP_SEX"]
        )
        res_m4["measurement_results"]["P6_invariance"]["GRP_IMMIG"]["steps"][0]["fit"]["rmsea"] = 0.141
        res_m4["measurement_results"]["P6_invariance"]["GRP_IMMIG"]["steps"][0]["fit"]["cfi"] = 0.991
        res_m4["measurement_results"]["P6_invariance"]["LANG_BG"] = copy.deepcopy(
            res_m4["measurement_results"]["P6_invariance"]["GRP_SEX"]
        )
        res_m4["measurement_results"]["P6_invariance"]["LANG_BG"]["steps"][0]["fit"]["cfi"] = 0.988
        dr_m4 = copy.deepcopy(dr)
        dr_m4["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "GRP_IMMIG": {"registry_codebook_codes": {"1": "Immigrant ancestry", "2": "Native-born"}},
            "LANG_BG": {"registry_codebook_codes": {"1": "Language ancestry minority", "2": "Majority language"}},
        }
        ntex_m4 = _write_run_files(folder, res_m4, dr_m4)
        for g_in, g_exp_sub in [
            (
                "Across immigrant ancestry, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_IMMIG.steps.2.delta_cfi}). "
                "The configural CFA also fails the RMSEA cutoff at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA also fails the RMSEA cutoff at "
                "\\val{results.measurement_results.P6_invariance.GRP_IMMIG.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Turning to immigrant ancestry, the configural model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi} before scalar invariance fails.",
                "Turning to immigrant ancestry, the configural model reaches "
                "CFI = \\val{results.measurement_results.P6_invariance.GRP_IMMIG.steps.0.fit.cfi} before scalar invariance fails.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                    )
                )
                == 1
            )
            o_g, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m4, data_report=dr_m4
            )
            assert g_exp_sub in o_g
            assert (
                released_facts.claim_number_conflict_findings(
                    o_g, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                )
                == []
            )

        # M2: paired \(...\)/\ensuremath{...} range endpoints, 'a/an <adj> X% of', modifier + missingness/rate,
        # paragraph-bounded unclosed \(, and 30 KB linear runtime
        spec_r30 = {"m_low": 23.0, "m_mid": 24.0, "m_high": 38.0}
        ntex_sp30 = _write_run_files(folder, res, dr, spec=spec_r30)
        for sp_in, sp_exp, check_inv in [
            (
                "Missingness ranged from \\(23\\%\\) to \\(24\\%\\) per item.",
                "Missingness was roughly one quarter of records per item.",
                True,
            ),
            (
                "Missingness was \\(23\\%\\)--\\(24\\%\\) per item.",
                "Missingness was roughly one quarter of records per item.",
                True,
            ),
            (
                "Missingness ranged from \\ensuremath{23\\%} to \\ensuremath{24\\%} per item.",
                "Missingness was roughly one quarter of records per item.",
                True,
            ),
            (
                "An estimated 38\\% of cases lacked a school code.",
                "An estimated substantial pre-exclusion share of cases lacked a school code.",
                True,
            ),
            (
                "An estimated 24\\% of cases lacked a school code.",
                "An estimated roughly one-quarter share of cases lacked a school code.",
                True,
            ),
            (
                "The 38\\% item-level missingness rate motivates checks.",
                "The substantial pre-exclusion item-level missingness rate motivates checks.",
                True,
            ),
            (
                "Items with 38\\% item-level missingness require care.",
                "Items with a substantial pre-exclusion share of item-level missingness require care.",
                True,
            ),
            (
                "Items with 24\\% item-level missingness require care.",
                "Items with roughly one quarter of item-level missingness require care.",
                True,
            ),
            (
                "In an equation typo \\(x = 1$.\n\nMissingness was roughly 23--24\\% per item in the plan.\n\nLater inline math \\(y = 2\\) closes.",
                "In an equation typo \\(x = 1$.\n\nMissingness was roughly one quarter of records per item in the plan.\n\nLater inline math \\(y = 2\\) closes.",
                True,
            ),
        ]:
            o_s1, _ = prose_checks.repair_reader_prose_artifacts(
                sp_in, str(folder), results=res, data_report=dr, spec=spec_r30
            )
            o_s2, _ = prose_checks.repair_reader_prose_artifacts(
                o_s1, str(folder), results=res, data_report=dr, spec=spec_r30
            )
            assert o_s1 == o_s2 == sp_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    o_s1, ntex_sp30, (), res, data_report=dr, output_dir=str(folder), spec=spec_r30
                )
                == []
            )
            if check_inv:
                (folder / "paper.tex").write_text(o_s1, encoding="utf-8")
                assert (
                    invariants.check_percentage_from_spec_not_run(
                        invariants.RunArtifacts(str(folder))
                    )
                    == []
                )

        t_m2 = time.perf_counter()
        unclosed_mp_blob = ("Missingness \\(24\\%. " * 1550)[:31000]
        _ = prose_checks.repair_reader_prose_artifacts(
            unclosed_mp_blob, str(folder), results=res, data_report=dr, spec=spec_r30
        )
        assert (time.perf_counter() - t_m2) < 0.30


def test_b71_diff_review_round_thirty_one_coord_rel_verbs_and_obj_nouns_mparen_math_ops_battery_pp_clauses_group_stopwords_and_jf_prior_tails(
    tmp_path: Path,
) -> None:
    """Round thirty-one diff-review regressions across M1..M4 and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "r31_case"
    with _activate(folder):
        ntex_base = _write_run_files(folder, res, dr)
        assert ntex_base

        # M1: coordinated relative verbs (leave/make/fail/tend/keep) and coordinated object nouns ('validity and support', 'precision and bias')
        for rel_in, rel_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and leave invariance untested motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and leaves invariance untested motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and make comparisons difficult motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and makes comparisons difficult motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and fail to converge motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and fails to converge motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and tend to persist motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and tends to persist motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and keep scores biased motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and keeps scores biased motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and support motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which undermine validity and support, motivate this study.",
                "One gap follows. X.\n\nThis gap, which undermines validity and support, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine precision and bias across subgroups motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines precision and bias across subgroups motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and support invariance motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and supports invariance motivates this study.",
            ),
        ]:
            o_r1, _ = prose_checks.repair_reader_prose_artifacts(
                rel_in, str(folder), results=res, data_report=dr
            )
            o_r2, _ = prose_checks.repair_reader_prose_artifacts(
                o_r1, str(folder), results=res, data_report=dr
            )
            assert o_r1 == o_r2 == rel_exp

        # M3: pipeline 'batteries' repaired after introductory PPs / subordinate clauses ending in '<det> <inst_mod> <singular_noun>,'
        for pipe_in, pipe_sub in [
            (
                "For a self-report scale, full categorical measurement batteries evaluate invariance.",
                "For a self-report scale, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "With a Likert scale, ordinal measurement batteries run in R.",
                "With a Likert scale, ordinal measurement analysis sets run in R.",
            ),
            (
                "Across the self-report subtest, full categorical measurement batteries evaluate invariance.",
                "Across the self-report subtest, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Although PISA uses a Likert scale, full categorical measurement batteries evaluate invariance.",
                "Although PISA uses a Likert scale, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Because students saw a self-report scale, full categorical measurement batteries evaluate invariance.",
                "Because students saw a self-report scale, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "A self-report scale, full categorical measurement batteries evaluate invariance.",
                "A self-report scale, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "The self-report scale, full categorical measurement batteries evaluate invariance.",
                "The self-report scale, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "The self-report scale, full categorical measurement battery results appear in Table 2.",
                "The self-report scale, full categorical measurement analysis set results appear in Table 2.",
            ),
            (
                "Students completed the attitude scale, full categorical measurement battery results appear in Table 2.",
                "Students completed the attitude scale, full categorical measurement analysis set results appear in Table 2.",
            ),
        ]:
            vp1, vprec = prose_checks.repair_pipeline_vocabulary(pipe_in)
            vp2, _ = prose_checks.repair_pipeline_vocabulary(vp1)
            assert vp1 == vp2 == pipe_sub
            assert vprec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp1, []) == []

        for inst_keep in [
            "Students completed the survey in school, and a self-report, six-item, classroom-level battery measured anxiety.",
            "In a self-report ordinal battery, items use four categories.",
        ]:
            vk1, vkrec = prose_checks.repair_pipeline_vocabulary(inst_keep)
            vk2, _ = prose_checks.repair_pipeline_vocabulary(vk1)
            assert vk1 == vk2 == inst_keep
            assert vkrec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vk1, []) == []

        # M4: generic codebook words ('first', 'second', 'test', 'other', 'public') never hijack P3_cfa group resolution
        res_m4 = copy.deepcopy(res)
        for g_extra, rm_v, cf_v in [
            ("IMMIG", 0.141, 0.991),
            ("LANG_HOME", 0.138, 0.988),
            ("SCH_SEC", 0.135, 0.986),
        ]:
            res_m4["measurement_results"]["P6_invariance"][g_extra] = copy.deepcopy(
                res_m4["measurement_results"]["P6_invariance"]["GRP_SEX"]
            )
            res_m4["measurement_results"]["P6_invariance"][g_extra]["steps"][0]["fit"]["rmsea"] = rm_v
            res_m4["measurement_results"]["P6_invariance"][g_extra]["steps"][0]["fit"]["cfi"] = cf_v
        dr_m4 = copy.deepcopy(dr)
        dr_m4["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "IMMIG": {
                "registry_codebook_codes": {
                    "1": "Native-born",
                    "2": "First-generation immigrant",
                    "3": "Second-generation immigrant",
                }
            },
            "LANG_HOME": {
                "registry_codebook_codes": {
                    "1": "Language of the test",
                    "2": "Other language",
                }
            },
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
        }
        ntex_m4 = _write_run_files(folder, res_m4, dr_m4)
        for g_in, g_exp_sub in [
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "First, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "First, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA test at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA test at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In the public-use file, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In the public-use file, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas for other respondents the configural model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "whereas for other respondents the single-group ordinal model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                    )
                )
                == 1
            )
            o_g1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m4, data_report=dr_m4
            )
            o_g2, _ = prose_checks.repair_reader_prose_artifacts(
                o_g1, str(folder), results=res_m4, data_report=dr_m4
            )
            assert o_g1 == o_g2
            assert g_exp_sub in o_g1
            assert (
                released_facts.claim_number_conflict_findings(
                    o_g1, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                )
                == []
            )

        # S1: JF_METHOD_NO_CLUSTERING rejects 'In prior studies of <topic>, ...' / 'In \textcite{a} and \textcite{b}, ...'
        # while accepting 'Because/Although \textcite{...} <neg>, here ...'
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies of mathematics anxiety, students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In \\textcite{ref_a} and \\textcite{ref_b}, single-level estimation was used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In \\textcite{ref_a}, \\textcite{ref_b}, and \\textcite{ref_c}, students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Because \\textcite{ref_a} did not release school identifiers, here observations are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Although \\textcite{ref_a} rejected single-level models, here students are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # M2: math subtraction/addition inside or across \(...\) and \ensuremath{...} preserved + 30 KB unclosed \[ < 0.35s
        spec_r31 = {
            "s_twenty_three": 23.0,
            "s_twenty_four": 24.0,
            "s_thirty_eight": 38.0,
            "s_ten": 10.0,
            "s_twenty_five": 25.0,
        }
        ntex_sp31 = _write_run_files(folder, res, dr, spec=spec_r31)
        for math_keep in [
            "In math \\(25\\%-24\\%\\) equals one point.",
            "In math \\ensuremath{25\\%-24\\%} equals one point.",
            "The residual was \\(24\\%-10\\%\\) in the check.",
            "The shift was \\(10\\% - 24\\%\\) in the table.",
            "The rate was \\(24\\%\\) + \\(2\\%\\) in the check.",
            "The rate was \\(2\\%\\) + \\(24\\%\\) in the check.",
            "The rate was \\ensuremath{24\\%} + \\ensuremath{2\\%} in the check.",
            "The residual was \\(0.50\\) - \\(24\\%\\) in the check.",
        ]:
            om1, _ = prose_checks.repair_reader_prose_artifacts(
                math_keep, str(folder), results=res, data_report=dr, spec=spec_r31
            )
            assert om1 == math_keep
            assert (
                released_facts.claim_number_conflict_findings(
                    om1, ntex_sp31, (), res, data_report=dr, output_dir=str(folder), spec=spec_r31
                )
                == []
            )

        om_rng, _ = prose_checks.repair_reader_prose_artifacts(
            "Missingness was \\(23\\%--24\\%\\) per item.",
            str(folder),
            results=res,
            data_report=dr,
            spec=spec_r31,
        )
        assert om_rng == "Missingness was roughly one quarter of records per item."

        t_dm = time.perf_counter()
        unclosed_dm_blob = ("Missing \\[24\\%. " * 1900)[:31000]
        _ = prose_checks.repair_reader_prose_artifacts(
            unclosed_dm_blob, str(folder), results=res, data_report=dr, spec=spec_r31
        )
        assert (time.perf_counter() - t_dm) < 0.35


def test_b71_diff_review_round_thirty_two_modal_perf_coord_objs_ddollar_menv_linear_battery_closed_pp_participial_group_colloc_and_jf_subj_tails(
    tmp_path: Path,
) -> None:
    """Round thirty-two diff-review regressions across M1..M4 and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "r32_case"
    with _activate(folder):
        ntex_base = _write_run_files(folder, res, dr)
        assert ntex_base

        # M1: modal/perfect/fail-to relative clauses with coordinated objects, multi-word 2nd object NPs,
        # non-ly pre-matrix adverbs ('thus'), and 30 KB dense back-reference runtime
        for rel_in, rel_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can undermine validity and support motivate this study.",
                "One gap follows. X.\n\nThis gap that can undermine validity and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have undermined validity and support motivate this study.",
                "One gap follows. X.\n\nThis gap that has undermined validity and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that fail to address validity and support motivate this study.",
                "One gap follows. X.\n\nThis gap that fails to address validity and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and parameter recovery motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and parameter recovery motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine the loadings and the item thresholds motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines the loadings and the item thresholds motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine precision and item bias motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines precision and item bias motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine precision and subgroup bias motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines precision and subgroup bias motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and support thus motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and support thus motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and support the model motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and supports the model motivates this study.",
            ),
        ]:
            o_r1, _ = prose_checks.repair_reader_prose_artifacts(
                rel_in, str(folder), results=res, data_report=dr
            )
            o_r2, _ = prose_checks.repair_reader_prose_artifacts(
                o_r1, str(folder), results=res, data_report=dr
            )
            assert o_r1 == o_r2 == rel_exp

        t_m1 = time.perf_counter()
        dense_br_blob = (
            "Two gaps follow. First, x.\n\n"
            + ("These two gaps that undermine validity and support also further ZZZZ. " * 420)
        )[:31000]
        _ = prose_checks.repair_reader_prose_artifacts(
            dense_br_blob, str(folder), results=res, data_report=dr
        )
        assert (time.perf_counter() - t_m1) < 0.35

        # M3: closed introductory PPs / pre-verb PPs preserve genuine instrument batteries,
        # while participial openers ('Using a Likert rubric, ...') repair pipeline batteries
        for inst_keep in [
            "In 2022, students completed a self-report, six-item ordinal battery.",
            "The survey in Grade 8 included a self-report, six-item ordinal battery.",
            "For mathematics anxiety, the survey included a self-report, six-item measurement battery.",
            "In 2022, students completed a brief, six-item, classroom-level battery.",
            "Because items use four categories, the survey had a self-report, six-item ordinal battery.",
        ]:
            vk1, vkrec = prose_checks.repair_pipeline_vocabulary(inst_keep)
            vk2, _ = prose_checks.repair_pipeline_vocabulary(vk1)
            assert vk1 == vk2 == inst_keep
            assert vkrec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vk1, []) == []

        for pipe_in, pipe_exp in [
            (
                "Using a Likert rubric, full categorical measurement batteries evaluate invariance.",
                "Using a Likert rubric, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Using a Likert rubric, the full categorical measurement battery evaluates invariance.",
                "Using a Likert rubric, the full categorical measurement analysis set evaluates invariance.",
            ),
        ]:
            vp1, vprec = prose_checks.repair_pipeline_vocabulary(pipe_in)
            vp2, _ = prose_checks.repair_pipeline_vocabulary(vp1)
            assert vp1 == vp2 == pipe_exp
            assert vprec["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp1, []) == []

        # M4: 'school clustering', 'public data release', 'grade-level', and 'for the other respondents'
        res_m4 = copy.deepcopy(res)
        for g_extra, rm_v, cf_v in [
            ("SCH_SEC", 0.135, 0.986),
            ("LANG_HOME", 0.138, 0.988),
            ("GRADE", 0.142, 0.990),
        ]:
            res_m4["measurement_results"]["P6_invariance"][g_extra] = copy.deepcopy(
                res_m4["measurement_results"]["P6_invariance"]["GRP_SEX"]
            )
            res_m4["measurement_results"]["P6_invariance"][g_extra]["steps"][0]["fit"]["rmsea"] = rm_v
            res_m4["measurement_results"]["P6_invariance"][g_extra]["steps"][0]["fit"]["cfi"] = cf_v
        dr_m4 = copy.deepcopy(dr)
        dr_m4["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "Language of the test", "2": "Other language"}},
            "GRADE": {"registry_codebook_codes": {"1": "Eighth grade", "2": "Tenth grade"}},
        }
        ntex_m4 = _write_run_files(folder, res_m4, dr_m4)
        for g_in, g_exp_sub in [
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because school clustering is not modeled, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because school clustering is not modeled, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In the public data release, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In the public data release, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For grade-level reporting, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For grade-level reporting, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because home resources were unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because home resources were unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because private tutoring was unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because private tutoring was unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas for the other respondents the configural model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "whereas for the other respondents the single-group ordinal model reaches "
                "CFI = \\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                    )
                )
                == 1
            )
            o_g1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m4, data_report=dr_m4
            )
            o_g2, _ = prose_checks.repair_reader_prose_artifacts(
                o_g1, str(folder), results=res_m4, data_report=dr_m4
            )
            assert o_g1 == o_g2
            assert g_exp_sub in o_g1
            assert (
                released_facts.claim_number_conflict_findings(
                    o_g1, ntex_m4, (), res_m4, data_report=dr_m4, output_dir=str(folder)
                )
                == []
            )

        # S1: active-voice 'Prior studies of <topic> treated ...' / 'Prior studies in this field used ...'
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of mathematics anxiety treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies in this field used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{ref_a} in a review treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies modeled schools and we treated students as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # M2: $$...$$ display math preserved + 30 KB unclosed \begin{equation*} linear scan < 0.35s
        spec_r32 = {"s_twenty_four": 24.0}
        ntex_sp32 = _write_run_files(folder, res, dr, spec=spec_r32)
        dd_in = "Display math $$x = 24\\%$$ holds here."
        dd_out, _ = prose_checks.repair_reader_prose_artifacts(
            dd_in, str(folder), results=res, data_report=dr, spec=spec_r32
        )
        assert dd_out == dd_in
        assert (
            released_facts.claim_number_conflict_findings(
                dd_out, ntex_sp32, (), res, data_report=dr, output_dir=str(folder), spec=spec_r32
            )
            == []
        )

        dd_prose_in = "Display math $$x = 1$$ holds, and missingness was 24\\% per item."
        dd_prose_out, _ = prose_checks.repair_reader_prose_artifacts(
            dd_prose_in, str(folder), results=res, data_report=dr, spec=spec_r32
        )
        assert dd_prose_out == "Display math $$x = 1$$ holds, and missingness was roughly one quarter of records per item."

        t_eq = time.perf_counter()
        eq_blob = ("\\begin{equation*}\nITA =~ 24\\% + ITB\n" * 900)[:31000] + "\\end{equation*}"
        _ = prose_checks.repair_reader_prose_artifacts(
            eq_blob, str(folder), results=res, data_report=dr, spec=spec_r32
        )
        assert (time.perf_counter() - t_eq) < 0.35


def test_b71_diff_review_round_thirty_three_coord_homograph_srel_caus_coord_objs_step17_perf_bare_pl_batteries_group_colloc_switches_jf_serial_commas_and_escaped_dollar_parity(
    tmp_path: Path,
) -> None:
    """Round 33 diff-review regressions: M1..M3 and S1..S2."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r33_active"
    with _activate(folder):
        # M1: coordinated homograph relative verbs, causative/modal coordinated objects,
        # compound-noun 2nd objects, and < 30 KB / < 0.25s cold Step 17 runtime.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and limit support motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and limits support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and bias fit motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and biases fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and lack support motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and lacks support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and test invariance motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and tests invariance motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and model clustering motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and models clustering motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and fit the data motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and fits the data motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that help researchers assess validity and precision motivate this study.",
                "One gap follows. X.\n\nThis gap that helps researchers assess validity and precision motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that make researchers misstate validity and precision motivate this study.",
                "One gap follows. X.\n\nThis gap that makes researchers misstate validity and precision motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can have consequences and implications motivate this study.",
                "One gap follows. X.\n\nThis gap that can have consequences and implications motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and test scores motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and test scores motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and support limit our study.",
                "One gap follows. X.\n\nThis gap that undermines validity and support limits our study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp

        prose_checks._B71_STEP17_CACHE.clear()
        srel_blob = (
            "Two gaps follow from this review. First, ordinal DIF is untested.\n\n"
            + (
                "These two gaps in the literature that remain open and constrain claims motivate our study, "
                "these two gaps that are open and have remained untested motivate checks, "
                "these two gaps that can be tested and help researchers assess validity motivate models, "
                "these two gaps that prior studies ignored motivate estimation, "
                "and we address these two gaps prior studies ignored by fitting WLSMV. "
                * 110
            )
        )[:31000]
        t_srel = time.perf_counter()
        _ = prose_checks.repair_reader_prose_artifacts(srel_blob, str(folder), results=res)
        assert (time.perf_counter() - t_srel) < 0.50
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: determinerless bare-plural survey batteries after instrument verbs preserved
        for inst_pl in [
            "In 2022, students completed self-report, six-item ordinal batteries.",
            "Students completed brief, six-item ordinal batteries.",
            "Schools administered standardized, six-item measurement batteries.",
            "In Grade 8, schools fielded self-report, six-item measurement batteries.",
            "In 2022, the survey included self-report, six-item ordinal batteries.",
        ]:
            v_pl, cnt_pl = prose_checks.repair_pipeline_vocabulary(inst_pl)
            assert v_pl == inst_pl
            assert cnt_pl["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_pl, []) == []

        for pipe_pl, exp_pl in [
            (
                "After schools completed testing, full categorical measurement batteries evaluate invariance.",
                "After schools completed testing, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Unlike standardized tests, full categorical measurement batteries evaluate invariance.",
                "Unlike standardized tests, full categorical measurement analysis sets evaluate invariance.",
            ),
        ]:
            vp_out, vp_cnt = prose_checks.repair_pipeline_vocabulary(pipe_pl)
            assert vp_out == exp_pl
            assert vp_cnt["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp_out, []) == []

        # M3: methodological collocations ('clustered by school', 'controls for home resources',
        # 'Accounting for school nesting') do not hijack P3_cfa away from para_cited GRP_SEX
        res_m_three = json.loads(json.dumps(res))
        res_m_three["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_three["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_three["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_three["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_three = json.loads(json.dumps(dr))
        dr_m_three["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_three = _write_run_files(folder, res_m_three, dr_m_three)
        kw_m_three = prose_checks._b71_group_keywords(
            ["GRP_SEX", "SCH_SEC", "LANG_HOME"], dr_m_three, str(folder)
        )
        assert "school" in kw_m_three["SCH_SEC"]
        assert "home" in kw_m_three["LANG_HOME"]
        for g_in, g_exp_sub in [
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because standard errors are not clustered by school, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because standard errors are not clustered by school, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Without controls for home resources, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Without controls for home resources, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Without controls for home access, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Without controls for home access, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Accounting for school nesting is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Accounting for school nesting is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Accounting for private schools is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Accounting for private schools is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Accounting for private schools improves precision, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Accounting for private schools improves precision, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Without controls for private tutoring, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Without controls for private tutoring, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across language at home, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across language at home, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_three, (), res_m_three, data_report=dr_m_three, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_three, data_report=dr_m_three
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_three, data_report=dr_m_three
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_three, (), res_m_three, data_report=dr_m_three, output_dir=str(folder)
                )
                == []
            )

        # S1: serial-comma topic lists in prior-literature openers still emit JF_METHOD_NO_CLUSTERING
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of school climate, classroom context, and math anxiety treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies of school climate, classroom context, and math anxiety, students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies of math anxiety, and in the present study, students were treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of math anxiety, and the present study, treated students as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # S2: escaped literal \$ right before closing $ ("$\$$" / "$100\$$") preserves even $ parity
        spec_r33 = {"s_twenty_four": 24.0}
        ntex_sp33 = _write_run_files(folder, res, dr, spec=spec_r33)
        for esc_in, esc_exp in [
            (
                "With symbol $\\$$, missingness was 24\\% per item.",
                "With symbol $\\$$, missingness was roughly one quarter of records per item.",
            ),
            (
                "With cost $100\\$$, missingness was 24\\% per item.",
                "With cost $100\\$$, missingness was roughly one quarter of records per item.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        esc_in, ntex_sp33, (), res, data_report=dr, output_dir=str(folder), spec=spec_r33
                    )
                )
                == 1
            )
            eo1, _ = prose_checks.repair_reader_prose_artifacts(
                esc_in, str(folder), results=res, data_report=dr, spec=spec_r33
            )
            eo2, _ = prose_checks.repair_reader_prose_artifacts(
                eo1, str(folder), results=res, data_report=dr, spec=spec_r33
            )
            assert eo1 == eo2
            assert eo1 == esc_exp
            assert (
                released_facts.claim_number_conflict_findings(
                    eo1, ntex_sp33, (), res, data_report=dr, output_dir=str(folder), spec=spec_r33
                )
                == []
            )


def test_b71_diff_review_round_thirty_four_coord_preds_parencite_pp_np2_step17_cache_bound_stacked_adj_batteries_setting_qualifiers_and_jf_serial_det_tails(
    tmp_path: Path,
) -> None:
    """Round 34 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r34_active"
    with _activate(folder):
        # M1: coordinated predicate adjectives/participles, \parencite and trailing PPs after
        # coordinated object NPs, expanded compound NP2 nouns, and < 30 KB Step 17 cache bound.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open and unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that is open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open and unresolved, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open and unresolved, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have remained open and untested motivate this study.",
                "One gap follows. X.\n\nThis gap that has remained open and untested motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been noted and ignored motivate this study.",
                "One gap follows. X.\n\nThis gap that has been noted and ignored motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be tested and resolved motivate this study.",
                "One gap follows. X.\n\nThis gap that can be tested and resolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open and unresolved and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that is open and unresolved and constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which undermine validity and support \\parencite{smith2020}, motivate this study.",
                "One gap follows. X.\n\nThis gap, which undermines validity and support \\parencite{smith2020}, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and model fit \\parencite{smith2020} motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and model fit \\parencite{smith2020} motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and model fit in our sample motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and model fit in our sample motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and test scores in this sample motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and test scores in this sample motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and model bias motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and model bias motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and hold in our sample motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and holds in our sample motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: stacked coordinate adjectives preserved on genuine survey batteries;
        # pipeline "batteries" after introductory prepositional/participial clauses rewritten.
        for inst_st in [
            "The study used a brief, self-report, six-item measurement battery.",
            "In 2022, the survey included a brief, self-report, six-item ordinal battery.",
            "The questionnaire contained brief, self-report, six-item ordinal batteries.",
            "The study used a brief, standardized, self-report, six-item measurement battery.",
        ]:
            v_st, cnt_st = prose_checks.repair_pipeline_vocabulary(inst_st)
            assert v_st == inst_st
            assert cnt_st["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_st, []) == []

        for pipe_st, exp_st in [
            (
                "In surveys administered nationwide, full categorical measurement batteries evaluate invariance.",
                "In surveys administered nationwide, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "In assessments fielded online, full categorical measurement batteries evaluate invariance.",
                "In assessments fielded online, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "With questionnaires completed electronically, full categorical measurement batteries evaluate invariance.",
                "With questionnaires completed electronically, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "For booklets answered digitally, full categorical measurement batteries evaluate invariance.",
                "For booklets answered digitally, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "In studies that used self-report, full categorical measurement batteries evaluate invariance.",
                "In studies that used self-report, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "In surveys that included self-report, full categorical measurement batteries evaluate invariance.",
                "In surveys that included self-report, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Often in questionnaires completed untimed, full categorical measurement batteries failed to converge.",
                "Often in questionnaires completed untimed, full categorical measurement analysis sets failed to converge.",
            ),
        ]:
            assert len(prose_checks.pipeline_vocabulary_findings(pipe_st, [])) >= 1
            vp_st, cnt_vp = prose_checks.repair_pipeline_vocabulary(pipe_st)
            assert vp_st == exp_st
            assert cnt_vp["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp_st, []) == []

        # M3: generic setting words ('school', 'home') do not hijack P3_cfa across either
        # len(para_cited) == 1 or len(para_cited) == 0 unless taxonomically qualified.
        res_m_four = json.loads(json.dumps(res))
        res_m_four["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_four["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_four["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_four["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_four = json.loads(json.dumps(dr))
        dr_m_four["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_four = _write_run_files(folder, res_m_four, dr_m_four)
        for g_in, g_exp_sub in [
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because items are administered across school classrooms, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because items are administered across school classrooms, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because items were selected for school surveys, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because items were selected for school surveys, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because questionnaires were written in plain English for high school students, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because questionnaires were written in plain English for high school students, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "In this national sample of high school students, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
                "In this national sample of high school students, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
            ),
            (
                "Because questionnaires were completed at home, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
                "Because questionnaires were completed at home, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
            ),
            (
                "Across school subjects, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
                "Across school subjects, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance across groups rests on a misfit baseline.",
            ),
            (
                "Across school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_four, (), res_m_four, data_report=dr_m_four, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_four, data_report=dr_m_four
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_four, data_report=dr_m_four
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_four, (), res_m_four, data_report=dr_m_four, output_dir=str(folder)
                )
                == []
            )

        # S1: serial-comma topic lists whose final item starts with a determiner still emit JF_METHOD_NO_CLUSTERING
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of the U.S. sample, the U.K. sample, and the OECD sample treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of school climate, classroom context, and the math scale treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of school climate, classroom context, and the present study treated students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of math anxiety used weights, and the baseline specification treated students as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_thirty_five_oxford_srel_inline_asides_modal_be_adv_subject_and_pp_batteries_multicited_keep_switch_hyphen_school_qual_and_jf_coord_vp(
    tmp_path: Path,
) -> None:
    """Round 35 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r35_active"
    with _activate(folder):
        # M1: 3-item Oxford-comma predicate adjectives/participles & coordinated object NPs,
        # inline \parencite / parenthetical asides before 'and'/'or', and modal 'be + adv/part + open'.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open, clear, and unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that is open, clear, and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open, clear, and unresolved, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open, clear, and unresolved, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been noted, discussed, and ignored motivate this study.",
                "One gap follows. X.\n\nThis gap that has been noted, discussed, and ignored motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity, precision, and support motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity, precision, and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which undermine validity, precision, and support, motivate this study.",
                "One gap follows. X.\n\nThis gap, which undermines validity, precision, and support, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open \\parencite{smith2020} and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open \\parencite{smith2020} and constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which are open \\parencite{smith2020} and unresolved, motivate this study.",
                "One gap follows. X.\n\nThis gap, which is open \\parencite{smith2020} and unresolved, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open (e.g., in Grade 8) and unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that is open (e.g., in Grade 8) and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be easily tested and resolved motivate this study.",
                "One gap follows. X.\n\nThis gap that can be easily tested and resolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that should be directly addressed and resolved motivate this study.",
                "One gap follows. X.\n\nThis gap that should be directly addressed and resolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be left open and untested motivate this study.",
                "One gap follows. X.\n\nThis gap that can be left open and untested motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: subject-position and post-nominal-PP coordinate-adjective survey batteries preserved;
        # clause-initial participial/prepositional adjuncts still rewritten.
        for inst_subj in [
            "A brief, self-report, six-item measurement battery had high internal consistency.",
            "The brief, self-report, six-item measurement battery shows high reliability.",
            "The self-report, six-item measurement battery yields reliable scores.",
            "A self-report, six-item ordinal battery can assess anxiety in five minutes.",
            "The brief, self-report, six-item measurement batteries were used in Grade 8.",
            "The self-report, six-item measurement batteries are scored on a four-point scale.",
            "In 2022, the brief, self-report, six-item ordinal battery failed to reach scalar invariance.",
            "Scores on a self-report, six-item ordinal battery ranged from 6 to 24.",
            "Items in the brief, self-report, six-item measurement battery tapped anxiety.",
            "Responses from a brief, self-report, six-item measurement battery were analyzed.",
        ]:
            v_su, cnt_su = prose_checks.repair_pipeline_vocabulary(inst_subj)
            assert v_su == inst_subj
            assert cnt_su["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_subj, []) == []

        for pipe_adj, exp_adj in [
            (
                "Based on a self-report rubric, full categorical measurement batteries evaluate invariance.",
                "Based on a self-report rubric, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Relying on a self-report condition, full categorical measurement batteries evaluate invariance.",
                "Relying on a self-report condition, full categorical measurement analysis sets evaluate invariance.",
            ),
        ]:
            assert len(prose_checks.pipeline_vocabulary_findings(pipe_adj, [])) >= 1
            vp_ad, cnt_ad = prose_checks.repair_pipeline_vocabulary(pipe_adj)
            assert vp_ad == exp_adj
            assert cnt_ad["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp_ad, []) == []

        # M3: len(para_cited) >= 2 enforces keep_switch on uncited sentences, and hyphenated
        # 'school-sector' / 'school-type' qualifiers rebind to SCH_SEC.
        res_m_five = json.loads(json.dumps(res))
        res_m_five["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_five["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_five["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_five["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_five = json.loads(json.dumps(dr))
        dr_m_five["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_five = _write_run_files(folder, res_m_five, dr_m_five)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) "
                "and across school sector "
                "(\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.2.delta_cfi}). "
                "Because private tutoring was unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because private tutoring was unmeasured, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) "
                "and across school sector "
                "(\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.2.delta_cfi}). "
                "Without controls for English proficiency, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Without controls for English proficiency, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) "
                "and across school sector "
                "(\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.2.delta_cfi}). "
                "For school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across school-sector subgroups, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across school-sector subgroups, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across school-type subgroups, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across school-type subgroups, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_five, (), res_m_five, data_report=dr_m_five, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_five, data_report=dr_m_five
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_five, data_report=dr_m_five
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_five, (), res_m_five, data_report=dr_m_five, output_dir=str(folder)
                )
                == []
            )

        # S1: coordinated VPs sharing a prior-literature or \textcite subject + appositive ', \textcite{...},'
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of mathematics anxiety used convenience samples and treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies examined mathematics anxiety and treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} analyzed PISA data and treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of the U.S. sample, the U.K. sample, and the German sample, \\textcite{smith2020}, treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies modeled schools and students are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_thirty_six_nonoxford_srel_three_vp_coord_construct_comma_possessive_batteries_data_for_and_group_switches_and_jf_following_prior(
    tmp_path: Path,
) -> None:
    """Round 36 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r36_active"
    with _activate(folder):
        # M1: non-Oxford 3-item predicate/object lists and 3-way coordinated relative VPs.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open, clear and unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that is open, clear and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open, clear and unresolved, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open, clear and unresolved, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been noted, discussed and ignored motivate this study.",
                "One gap follows. X.\n\nThis gap that has been noted, discussed and ignored motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity, precision and support motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity, precision and support motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which undermine validity, precision and support, motivate this study.",
                "One gap follows. X.\n\nThis gap, which undermines validity, precision and support, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open, limit precision, and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open, limits precision, and constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which undermine validity, limit precision, and constrain claims, motivate this study.",
                "One gap follows. X.\n\nThis gap, which undermines validity, limits precision, and constrains claims, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nWe address these two gaps, which remain open, limit precision, and constrain claims, by fitting WLSMV.",
                "One gap follows. X.\n\nWe address this gap, which remains open, limits precision, and constrains claims, by fitting WLSMV.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open, limit precision and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open, limits precision and constrains claims motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: '<prep/inf> the self-report construct,' pipeline batteries detected & rewritten;
        # uncomma'd completed introductory PPs and possessive determiners preserved.
        for inst_keep in [
            "In PISA 2022 the brief, self-report, six-item measurement battery had high reliability.",
            "The questionnaire's self-report, six-item measurement battery had high reliability.",
            "PISA's brief, self-report, six-item measurement battery had high internal consistency.",
            "In a brief, self-report, six-item ordinal battery, items use four categories.",
        ]:
            vk, cnt_k = prose_checks.repair_pipeline_vocabulary(inst_keep)
            assert vk == inst_keep
            assert cnt_k["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_keep, []) == []

        for pipe_c, exp_c in [
            (
                "To test the self-report construct, full categorical measurement batteries evaluate invariance.",
                "To test the self-report construct, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "Consistent with the self-report construct, full categorical measurement batteries evaluate invariance.",
                "Consistent with the self-report construct, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "To test the self-report, full categorical measurement batteries evaluate invariance.",
                "To test the self-report, full categorical measurement analysis sets evaluate invariance.",
            ),
            (
                "The self-report notion, full categorical measurement battery results appear in Table 2.",
                "The self-report notion, full categorical measurement analysis set results appear in Table 2.",
            ),
        ]:
            assert len(prose_checks.pipeline_vocabulary_findings(pipe_c, [])) >= 1
            vp_c, cnt_c = prose_checks.repair_pipeline_vocabulary(pipe_c)
            assert vp_c == exp_c
            assert cnt_c["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp_c, []) == []

        # M3: 'data for <group_kw>' noun complements do not hijack P3_cfa, while explicit
        # '<group> groups' / 'in the <group> analysis/model' / 'within/with respect to/regarding'
        # / 5-token 'between' switches rebind cleanly.
        res_m_six = json.loads(json.dumps(res))
        res_m_six["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_six["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_six["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_six["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_six = json.loads(json.dumps(dr))
        dr_m_six["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_six = _write_run_files(folder, res_m_six, dr_m_six)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because data for private tutoring were unavailable, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because data for private tutoring were unavailable, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because payments for private tutoring were unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because payments for private tutoring were unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) "
                "and across school sector "
                "(\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.2.delta_cfi}). "
                "Because data for private tutoring were unavailable, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because data for private tutoring were unavailable, the single-group ordinal CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "School-sector groups show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "School-sector groups show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "In the school-sector analysis, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In the school-sector analysis, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "In the home-language model, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In the home-language model, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Within school-sector strata, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Within school-sector strata, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "With respect to school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "With respect to school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Regarding home language, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Regarding home language, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Between the two main school types, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Between the two main school types, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_six, (), res_m_six, data_report=dr_m_six, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_six, data_report=dr_m_six
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_six, data_report=dr_m_six
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_six, (), res_m_six, data_report=dr_m_six, output_dir=str(folder)
                )
                == []
            )

        # S1: Following/Consistent-with prior studies does not mask current-study clustering disclosure,
        # while prior-literature fit/estimated single-level models, shared-verb NP coordination, and
        # 'Students in prior studies were treated as independent' still emit JF_METHOD_NO_CLUSTERING.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Following prior studies, ordinal CFA fits a one-factor model and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Following \\textcite{smith2020}, unweighted WLSMV estimates thresholds and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Consistent with prior studies, item calibration uses WLSMV and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies fit single-level models.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} analyzed PISA data and estimated single-level models.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies used convenience samples and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in prior studies were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies used school weights and students are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_thirty_seven_coord_obj_rel_shared_modal_inf_past_pipeline_and_ous_possessive_batteries_whereas_by_sector_and_jf_unlike_modeled_as(
    tmp_path: Path,
) -> None:
    """Round 37 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_thirty_seven_active"
    with _activate(folder):
        # M1: 2-way and 3-way coordinated object-relative clauses (restrictive, non-restrictive,
        # contact, and non-Oxford) + shared-modal / negated-do / catenative bare-infinitive VPs.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies note, discuss, and ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies note, discuss, and ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which prior studies note, discuss, and ignore, motivate this study.",
                "One gap follows. X.\n\nThis gap, which prior studies note, discuss, and ignore, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which prior studies note, discuss and ignore, motivate this study.",
                "One gap follows. X.\n\nThis gap, which prior studies note, discuss and ignore, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps prior studies note, discuss, and ignore motivate this study.",
                "One gap follows. X.\n\nThis gap prior studies note, discuss, and ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that we note and ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that we note and ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which researchers ignored and omitted, motivate this study.",
                "One gap follows. X.\n\nThis gap, which researchers ignored and omitted, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not bias estimates or constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that does not bias estimates or constrain claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that did not bias estimates or constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that did not bias estimates or constrain claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot bias estimates or constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that cannot bias estimates or constrain claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can bias estimates, distort inference, and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that can bias estimates, distort inference, and constrain claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can bias estimates and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that can bias estimates and constrain claims motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: past-tense & adverb-modified pipeline 'batteries' detected and rewritten;
        # possessive-determined and '-ous' coordinate-adjective survey batteries preserved.
        for inst_keep in [
            "Students completed PISA's brief, six-item measurement battery.",
            "Schools administered PISA's six-item, four-category ordinal battery.",
            "Students completed the survey's polytomous, self-report, six-item ordinal battery.",
            "The study used an anonymous, self-report, six-item measurement battery.",
            "To validate the self-report, six-item ordinal battery used in PISA, we fit CFA.",
        ]:
            vk, cnt_k = prose_checks.repair_pipeline_vocabulary(inst_keep)
            assert vk == inst_keep
            assert cnt_k["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_keep, []) == []

        for pipe_c, exp_c in [
            (
                "To test the self-report, full categorical measurement batteries evaluated invariance.",
                "To test the self-report, full categorical measurement analysis sets evaluated invariance.",
            ),
            (
                "To test the self-report, full categorical measurement batteries jointly evaluate invariance.",
                "To test the self-report, full categorical measurement analysis sets jointly evaluate invariance.",
            ),
            (
                "To test the self-report six-item structure, full categorical measurement batteries evaluated invariance.",
                "To test the self-report six-item structure, full categorical measurement analysis sets evaluated invariance.",
            ),
            (
                "In the self-report follow-up, full categorical measurement batteries evaluated invariance.",
                "In the self-report follow-up, full categorical measurement analysis sets evaluated invariance.",
            ),
            (
                "To validate our Likert-type, six-item latent structure, full categorical measurement batteries ran in R.",
                "To validate our Likert-type, six-item latent structure, full categorical measurement analysis sets ran in R.",
            ),
        ]:
            assert len(prose_checks.pipeline_vocabulary_findings(pipe_c, [])) >= 1
            vp_c, cnt_c = prose_checks.repair_pipeline_vocabulary(pipe_c)
            assert vp_c == exp_c
            assert cnt_c["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(vp_c, []) == []

        # M3: 'whereas/while by/for <group>,' contrast clauses rebind to SCH_SEC rather than GRP_SEX,
        # 'With fees / Given demand for private tutoring' do not hijack GRP_SEX, and
        # '<group> models/analyses' + 'Under the <group> model' switches rebind cleanly.
        res_m_seven = json.loads(json.dumps(res))
        res_m_seven["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_seven["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_seven["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_seven["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_seven = json.loads(json.dumps(dr))
        dr_m_seven["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_seven = _write_run_files(folder, res_m_seven, dr_m_seven)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas by school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "whereas by school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "while for public and private schools, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "while for public and private schools, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Whereas by school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas by school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "With fees for private tutoring unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "With fees for private tutoring unmeasured, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Given demand for private tutoring, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Given demand for private tutoring, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "School-sector models show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "School-sector models show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Home-language analyses show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Home-language analyses show scalar invariance, yet the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Under the school-sector model, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Under the school-sector model, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_seven, (), res_m_seven, data_report=dr_m_seven, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_seven, data_report=dr_m_seven
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_seven, data_report=dr_m_seven
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_seven, (), res_m_seven, data_report=dr_m_seven, output_dir=str(folder)
                )
                == []
            )

        # S1: Unlike / Rather than / Instead of / As no / multi-citation Following openers do not
        # trigger false JF_METHOD_NO_CLUSTERING, while 'Prior studies modeled students as independent
        # observations' still emits JF_METHOD_NO_CLUSTERING.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike prior studies, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Rather than fitting a two-level model, unweighted WLSMV treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Instead of fitting a multilevel model, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. As no school identifiers were released, unweighted WLSMV treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Following \\textcite{a}, \\textcite{b}, \\textcite{c}, and \\textcite{d}, ordinal CFA fits a one-factor model and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies modeled students as independent observations.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_thirty_eight_causative_inf_repeated_rel_pron_passive_and_subord_batteries_long_contrast_switches_and_jf_multisent_window(
    tmp_path: Path,
) -> None:
    """Round 38 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_thirty_eight_active"
    with _activate(folder):
        # M1: causative/catenative bare infinitives under negated do/did/modals, finite VPs
        # after fail/make/let, orel_extra_verb_pat in V1, and repeated that/which coordination.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not bias estimates or help researchers compare groups motivate this study.",
                "One gap follows. X.\n\nThis gap that does not bias estimates or help researchers compare groups motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot bias estimates or fail to converge motivate this study.",
                "One gap follows. X.\n\nThis gap that cannot bias estimates or fail to converge motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that did not bias estimates or tend to inflate loadings motivate this study.",
                "One gap follows. X.\n\nThis gap that did not bias estimates or tend to inflate loadings motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that fail to converge, remain open, and constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that fails to converge, remains open, and constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that fail to converge and remain unresolved motivate this study.",
                "One gap follows. X.\n\nThis gap that fails to converge and remains unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which fail to converge, and therefore constrain claims, motivate this study.",
                "One gap follows. X.\n\nThis gap, which fails to converge, and therefore constrains claims, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that researchers analyzed, discussed, and ignored motivate this study.",
                "One gap follows. X.\n\nThis gap that researchers analyzed, discussed, and ignored motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which prior studies analyzed, discuss, and ignore, motivate this study.",
                "One gap follows. X.\n\nThis gap, which prior studies analyzed, discuss, and ignore, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies note and that we address motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies note and that we address motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and that constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and that constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and that prior studies note motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and that prior studies note motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies note and that remain open motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies note and that remains open motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: reduced passive-participle modifiers ('used by teachers', 'provided by PISA',
        # 'modeled in Mplus', 'used in U.S. schools', 'used in prior studies') and subordinate-clause
        # subject batteries ('Because/Although/While the/PISA's self-report, six-item ... battery') preserved.
        for inst_keep in [
            "Students completed a brief, six-item measurement battery used by teachers.",
            "Students completed a brief, six-item measurement battery provided in the booklet.",
            "Students completed a brief, six-item measurement battery modeled in Mplus.",
            "To validate the self-report, six-item ordinal battery used in U.S. schools, we fit CFA.",
            "To validate the self-report, six-item ordinal battery used in prior studies, we fit CFA.",
            "To validate the self-report, six-item ordinal battery provided by PISA, we fit CFA.",
            "To validate the self-report, six-item ordinal battery assessed here, we fit CFA.",
            "Because the self-report, six-item ordinal battery was brief, completion was high.",
            "Although the self-report, six-item measurement battery had high alpha, invariance failed.",
            "While PISA's self-report, six-item measurement battery is brief, reliability is high.",
        ]:
            vk, cnt_k = prose_checks.repair_pipeline_vocabulary(inst_keep)
            assert vk == inst_keep
            assert cnt_k["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_keep, []) == []

        # M3: 'Because differences between public and private schools' / 'Although enrollment across...'
        # do not hijack GRP_SEX, while 7+ word 'whereas for ...' and 'whereas on/in <group>,' rebind cleanly.
        res_m_eight = json.loads(json.dumps(res))
        res_m_eight["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_eight["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_eight["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_eight["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_eight = json.loads(json.dumps(dr))
        dr_m_eight["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_eight = _write_run_files(folder, res_m_eight, dr_m_eight)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Because differences between public and private schools were unmodeled, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Because differences between public and private schools were unmodeled, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Although enrollment across public and private schools varies, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Although enrollment across public and private schools varies, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas for students speaking English or another language at home, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "whereas for students speaking English or another language at home, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas on home language, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "whereas on home language, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.LANG_HOME.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "whereas in school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "whereas in school sector, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_eight, (), res_m_eight, data_report=dr_m_eight, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_eight, data_report=dr_m_eight
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_eight, data_report=dr_m_eight
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_eight, (), res_m_eight, data_report=dr_m_eight, output_dir=str(folder)
                )
                == []
            )

        # S1: earlier sentence intro clauses in win_lo window, Oxford-comma main-clause object lists,
        # and paired ', which ...,' relative clauses on current-study subjects do not trigger false JF_METHOD_NO_CLUSTERING.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nBecause the items are ordinal, we use unweighted WLSMV. Unlike \\textcite{smith2020}, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nIn this study, estimation uses unweighted WLSMV. Unlike prior studies, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, ordinal CFA fits configural, metric, and scalar models and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, this study, which lacks school identifiers, treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_thirty_nine_modal_causative_three_way_rel_pron_nonrestr_mixed_rel_passive_to_as_batteries_on_because_confounders_and_jf_nonrestr_rel(
    tmp_path: Path,
) -> None:
    """Round 39 diff-review regressions: M1..M3 and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "r39_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: do/did/modal + causative/catenative/complement relative VPs, 3-way repeated-pronoun
        # subject/object relatives, and non-restrictive ', which ... and which ...,' mixed pairs.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not fail to converge motivate this study.",
                "One gap follows. X.\n\nThis gap that does not fail to converge motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not help researchers compare groups motivate this study.",
                "One gap follows. X.\n\nThis gap that does not help researchers compare groups motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not help applied researchers compare groups motivate this study.",
                "One gap follows. X.\n\nThis gap that does not help applied researchers compare groups motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores unreliable motivate this study.",
                "One gap follows. X.\n\nThis gap that cannot make scores unreliable motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make item scores hard to interpret motivate this study.",
                "One gap follows. X.\n\nThis gap that cannot make item scores hard to interpret motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open, that limit precision, and that constrain claims motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open, that limits precision, and that constrains claims motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open, which limit precision, and which constrain claims, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open, which limits precision, and which constrains claims, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies note, that we address, and that reviewers ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies note, that we address, and that reviewers ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which prior studies note and which remain open, motivate this study.",
                "One gap follows. X.\n\nThis gap, which prior studies note and which remains open, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open and which prior studies note, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open and which prior studies note, motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: reduced passive-participle modifiers headed by 'to', 'as', and 'without' preserved.
        for inst_keep in [
            "Students completed a brief, six-item measurement battery used to assess anxiety.",
            "Students completed a brief, six-item measurement battery used as a screener.",
            "Students completed a brief, six-item measurement battery modeled as unidimensional.",
            "Students completed a brief, six-item measurement battery treated as ordinal.",
            "To validate the self-report, six-item ordinal battery used to assess anxiety, we fit CFA.",
            "To validate the self-report, six-item ordinal battery provided to schools, we fit CFA.",
            "To validate the self-report, six-item ordinal battery used as a screener, we fit CFA.",
            "To validate the self-report, six-item ordinal battery tested without calculators, we fit CFA.",
        ]:
            vk, cnt_k = prose_checks.repair_pipeline_vocabulary(inst_keep)
            assert vk == inst_keep
            assert cnt_k["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_keep, []) == []

        # M3: unguarded 'Reporting/Focusing/Conditioning on <NP>' and mid-sentence 'because' confounders
        # do not hijack GRP_SEX configural CFA rebinding.
        res_m_nine = json.loads(json.dumps(res))
        res_m_nine["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_nine["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_nine["measurement_results"]["P6_invariance"]["LANG_HOME"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_nine["measurement_results"]["P6_invariance"]["LANG_HOME"]["steps"][0]["fit"]["rmsea"] = 0.172
        dr_m_nine = json.loads(json.dumps(dr))
        dr_m_nine["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
            "LANG_HOME": {"registry_codebook_codes": {"1": "English at home", "2": "Other language at home"}},
        }
        ntex_m_nine = _write_run_files(folder, res_m_nine, dr_m_nine)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Reporting on private schools is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Reporting on private schools is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Focusing on public and private schools is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Focusing on public and private schools is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Focusing on public and private schools is planned for future work, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Focusing on public and private schools is planned for future work, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Conditioning on home language is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Conditioning on home language is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "because clustering across public and private schools was unmodeled, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "because clustering across public and private schools was unmodeled, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "because anxiety between public and private schools varies, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "because anxiety between public and private schools varies, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_nine, (), res_m_nine, data_report=dr_m_nine, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_nine, data_report=dr_m_nine
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_nine, data_report=dr_m_nine
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_nine, (), res_m_nine, data_report=dr_m_nine, output_dir=str(folder)
                )
                == []
            )

        # S1: prior-literature subjects with ', which/who ...,' still require current-study clustering,
        # while passive/active sampling-unit subjects with ', who ...,' satisfy JF_METHOD_NO_CLUSTERING.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies, which lacked school identifiers, treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020}, who lacked school identifiers, treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies, which lacked school identifiers, used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, students, who are nested in schools, are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, we treat students, who are nested in schools, as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_mod_caus_matrix_vp_srel_and_that_orel_branch_two_three_deferral_confounders_jf_nonrestr_intro_and_coord_passive_battery(
    tmp_path: Path,
) -> None:
    """Round 40 diff-review regressions: M1, M2, S1, and S2."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "r40_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: do/did/modal causative/catenative/complement relative VPs followed by 'limit model fit' /
        # 'also limit model fit' / 'bias item scores', bare-infinitive 'do not help resolve the problem',
        # and transitive '<srel> and that <orel>' pairs.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not fail to converge limit model fit.",
                "One gap follows. X.\n\nThis gap that does not fail to converge limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not tend to persist limit test use.",
                "One gap follows. X.\n\nThis gap that does not tend to persist limits test use.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not fail to converge also limit model fit.",
                "One gap follows. X.\n\nThis gap that does not fail to converge also limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not fail to converge bias item scores.",
                "One gap follows. X.\n\nThis gap that does not fail to converge biases item scores.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores unreliable limit model fit.",
                "One gap follows. X.\n\nThis gap that cannot make scores unreliable limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores unreliable bias item scores.",
                "One gap follows. X.\n\nThis gap that cannot make scores unreliable biases item scores.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not help resolve the problem motivate this study.",
                "One gap follows. X.\n\nThis gap that does not help resolve the problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine score validity and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines score validity and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that concern test scores and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that concerns test scores and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that limit model fit and that present work uses motivate this study.",
                "One gap follows. X.\n\nThis gap that limits model fit and that present work uses motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: Branch 2/3 '<group> invariance/analyses/subgroups' deferral/privative/sparsity confounders
        # do not hijack GRP_SEX configural CFA rebinding.
        res_m_ten = json.loads(json.dumps(res))
        res_m_ten["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_ten["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_ten = json.loads(json.dumps(dr))
        dr_m_ten["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        ntex_m_ten = _write_run_files(folder, res_m_ten, dr_m_ten)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Although school-sector invariance is deferred, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Although school-sector invariance is deferred, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Without school-sector invariance analyses, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Without school-sector invariance analyses, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "because private-school subgroups are small, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "because private-school subgroups are small, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "School-sector invariance is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "School-sector invariance is omitted, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_ten, (), res_m_ten, data_report=dr_m_ten, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_ten, data_report=dr_m_ten
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_ten, data_report=dr_m_ten
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_ten, (), res_m_ten, data_report=dr_m_ten, output_dir=str(folder)
                )
                == []
            )

        # S1: sampling-unit ', who in \textcite{...} ...,' and introductory 'Unlike/Following/Because \textcite{...}, who ...,'
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students, who in \\textcite{smith2020} were nested in schools, are treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We treat students, who in prior studies were nested in schools, as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike \\textcite{smith2020}, who lacked school identifiers, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Unlike prior studies, which lacked school identifiers, we treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Following \\textcite{smith2020}, who lacked school identifiers, ordinal CFA treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Because \\textcite{oecd2023}, which released the public file, masked school IDs, we treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing

        # S2: coordinated reduced passive participles ('used and validated in PISA', 'tested and validated across schools')
        for inst_keep in [
            "To validate the self-report, six-item ordinal battery used and validated in PISA, we fit CFA.",
            "To validate the self-report, six-item ordinal battery tested and validated across schools, we fit CFA.",
            "Students completed a brief, six-item measurement battery used, tested, and validated in PISA.",
        ]:
            vk, cnt_k = prose_checks.repair_pipeline_vocabulary(inst_keep)
            assert vk == inst_keep
            assert cnt_k["survivors"] == []
            assert prose_checks.pipeline_vocabulary_findings(inst_keep, []) == []


def test_b71_diff_review_round_forty_one_tough_comp_lexical_obj_coord_srel_mixed_orel_pre_comma_deferral_and_small_deltas_and_jf_however_unlike_in_authors(
    tmp_path: Path,
) -> None:
    """Round 41 diff-review regressions: M1, M2, and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "r41_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: lexical-object tough-complement clauses ('make scores difficult to interpret',
        # 'leave groups hard to compare') vs dummy 'it', and coordinated '<srel> + and that/which <orel>'.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores difficult to interpret limit model fit.",
                "One gap follows. X.\n\nThis gap that cannot make scores difficult to interpret limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot leave groups hard to compare limit model fit.",
                "One gap follows. X.\n\nThis gap that cannot leave groups hard to compare limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores difficult to interpret limit item fit in practice.",
                "One gap follows. X.\n\nThis gap that cannot make scores difficult to interpret limits item fit in practice.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make scores difficult to interpret limit score use in practice.",
                "One gap follows. X.\n\nThis gap that cannot make scores difficult to interpret limits score use in practice.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that cannot make it difficult to compare groups limit model fit.",
                "One gap follows. X.\n\nThis gap that cannot make it difficult to compare groups limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine score validity and model fit and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines score validity and model fit and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine score validity and distort model fit and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines score validity and distorts model fit and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that do not bias estimates or distort fit and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that does not bias estimates or distort fit and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which remain open and limit precision and which prior studies ignore, motivate this study.",
                "One gap follows. X.\n\nThis gap, which remains open and limits precision and which prior studies ignore, motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: pre-comma Branch 1 deferral/sparsity predicates ('Although for private schools sample sizes are small,',
        # 'Although across public and private schools invariance is deferred,', 'For private schools invariance is deferred,')
        # do not hijack GRP_SEX, while 'School-sector invariance shows small metric deltas, and ...' switches to SCH_SEC.
        res_m_eleven = json.loads(json.dumps(res))
        res_m_eleven["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_eleven["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_eleven = json.loads(json.dumps(dr))
        dr_m_eleven["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        ntex_m_eleven = _write_run_files(folder, res_m_eleven, dr_m_eleven)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Although for private schools sample sizes are small, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Although for private schools sample sizes are small, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Although across public and private schools invariance is deferred, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Although across public and private schools invariance is deferred, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "School-sector invariance shows small metric deltas, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "School-sector invariance shows small metric deltas, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_eleven, (), res_m_eleven, data_report=dr_m_eleven, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_eleven, data_report=dr_m_eleven
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_eleven, data_report=dr_m_eleven
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_eleven, (), res_m_eleven, data_report=dr_m_eleven, output_dir=str(folder)
                )
                == []
            )

        # S1: 'However, unlike \textcite{...}, who ...' satisfies JF_METHOD_NO_CLUSTERING while
        # 'In \textcite{...}/prior studies, [who/which ...,] the authors/researchers treated...' emits it.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. However, unlike \\textcite{smith2020}, who lacked school identifiers, we treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In \\textcite{smith2020}, who analyzed U.S. schools, the authors treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, which lacked school identifiers, researchers treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. However, in prior studies, which lacked school identifiers, researchers used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_two_aside_mixed_orel_reverse_coord_srel_tough_perf_intro_pp_comma_deferral_and_jf_prior_rel_clauses(
    tmp_path: Path,
) -> None:
    """Round 42 diff-review regressions: M1, M2, and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "round_forty_two_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: inline asides before 'and/or that/which <orel>', reverse mixed '<orel> + and/or that/which <coordinated srel>',
        # and copular/inchoative/modal-be tough-complement + perfect complement/tough clauses.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine model fit \\parencite{smith2020} and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines model fit \\parencite{smith2020} and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine score validity and distort model fit \\parencite{smith2020} and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines score validity and distorts model fit \\parencite{smith2020} and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine score validity and model fit (e.g., in CFA) and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines score validity and model fit (e.g., in CFA) and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain open and unresolved \\parencite{smith2020} and that prior studies ignore motivate this study.",
                "One gap follows. X.\n\nThis gap that remains open and unresolved \\parencite{smith2020} and that prior studies ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies ignore and that undermine model fit and distort estimates motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies ignore and that undermines model fit and distorts estimates motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prior studies ignore and that undermine score validity and model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that prior studies ignore and that undermines score validity and model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which prior studies ignore and which remain open and limit precision, motivate this study.",
                "One gap follows. X.\n\nThis gap, which prior studies ignore and which remains open and limits precision, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that is difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that remain hard to address limit model fit.",
                "One gap follows. X.\n\nThis gap that remains hard to address limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that can be difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have made scores difficult to interpret limit model fit.",
                "One gap follows. X.\n\nThis gap that has made scores difficult to interpret limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have made it difficult to compare groups limit model fit.",
                "One gap follows. X.\n\nThis gap that has made it difficult to compare groups limits model fit.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 30000

        # M2: comma-terminated introductory subgroup PPs ('For private schools, invariance is deferred, and ...',
        # 'Across public and private schools, invariance is deferred, and ...', 'In private schools, cell counts are sparse, and ...',
        # 'Although for private schools, sample sizes are small, ...') do not hijack GRP_SEX, while legitimate switches work.
        res_m_twelve = json.loads(json.dumps(res))
        res_m_twelve["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_twelve["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_twelve = json.loads(json.dumps(dr))
        dr_m_twelve["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        ntex_m_twelve = _write_run_files(folder, res_m_twelve, dr_m_twelve)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public and private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public and private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In private schools, cell counts are sparse, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In private schools, cell counts are sparse, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Although for private schools, sample sizes are small, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Although for private schools, sample sizes are small, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For public and private schools, scalar invariance holds, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For public and private schools, scalar invariance holds, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_twelve, (), res_m_twelve, data_report=dr_m_twelve, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_twelve, data_report=dr_m_twelve
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_twelve, data_report=dr_m_twelve
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_twelve, (), res_m_twelve, data_report=dr_m_twelve, output_dir=str(folder)
                )
                == []
            )

        # S1: relative clauses ('which' / 'who' / 'that' / 'where') modifying prior literature emit JF_METHOD_NO_CLUSTERING,
        # while current-study relative clauses ('Our models, which ...', '... whereas we use single-level estimation') pass.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies, which treated students as independent, relied on ML.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020}, who modeled observations as independent observations, reported high reliability.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Earlier studies that used single-level estimation reported high reliability.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies where students were treated as independent, bias emerged.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our models, which use single-level estimation, treat responses as ordinal.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies, which treated students as independent, relied on ML, whereas we use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_three_have_become_passive_res_coord_comp_cold_step_perf_paren_serial_slash_disc_deferral_and_jf_post_pp_obj_rel(
    tmp_path: Path,
) -> None:
    """Round 43 diff-review regressions: M1, M2, and S1."""
    res = _demo_results()
    dr = _demo_data_report()

    folder = tmp_path / "round_forty_three_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: 'have become ...', perfect inchoatives ('have remained/appeared/seemed'), passive resultative/tough
        # ('are/been/can be left/rendered'), coordinated object complements, and true-cold Step 17 timing.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have become clear motivate this study.",
                "One gap follows. X.\n\nThis gap that has become clear motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have become difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that has become difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and have become difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and has become difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have remained difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that has remained difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have appeared hard to address limit model fit.",
                "One gap follows. X.\n\nThis gap that has appeared hard to address limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have seemed impossible to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that has seemed impossible to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can have remained difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that can have remained difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are left unclear motivate this study.",
                "One gap follows. X.\n\nThis gap that is left unclear motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are left difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that is left difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are rendered incomparable limit model fit.",
                "One gap follows. X.\n\nThis gap that is rendered incomparable limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been rendered difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that has been rendered difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be left unclear motivate this study.",
                "One gap follows. X.\n\nThis gap that can be left unclear motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have made scores unreliable and difficult to interpret limit model fit.",
                "One gap follows. X.\n\nThis gap that has made scores unreliable and difficult to interpret limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that make scores unreliable and difficult to interpret limit model fit.",
                "One gap follows. X.\n\nThis gap that makes scores unreliable and difficult to interpret limits model fit.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp

        import gc

        re.purge()
        prose_checks._B71_STEP17_CACHE.clear()
        gc.collect()
        cold_blob = (
            "Two gaps follow from this review. First, ordinal DIF is untested.\n\n"
            + (
                "These two gaps in the literature that remain open and constrain claims motivate our study, "
                "these two gaps that are open and have remained untested motivate checks, "
                "these two gaps that can be tested and help researchers assess validity motivate models, "
                "these two gaps that prior studies ignored motivate estimation, "
                "and we address these two gaps prior studies ignored by fitting WLSMV. "
                * 110
            )
        )[:31000]
        t_cold = time.perf_counter()
        _ = prose_checks.repair_reader_prose_artifacts(cold_blob, str(folder), results=res)
        assert (time.perf_counter() - t_cold) < 0.35
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: parentheticals, serial commas, slashes, and paired discourse connectors before deferral predicates.
        res_m_thirteen = json.loads(json.dumps(res))
        res_m_thirteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_thirteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_thirteen = json.loads(json.dumps(dr))
        dr_m_thirteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        ntex_m_thirteen = _write_run_files(folder, res_m_thirteen, dr_m_thirteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools ($n = 42$), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools ($n = 42$), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools (where $n = 42$ is recorded; see Table 1), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools (where $n = 42$ is recorded; see Table 1), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public and private schools (see Table 1), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public and private schools (see Table 1), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public, private, and Catholic schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public, private, and Catholic schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public/private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public/private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Invariance across private schools, however, is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Invariance across private schools, however, is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_thirteen, (), res_m_thirteen, data_report=dr_m_thirteen, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_thirteen, data_report=dr_m_thirteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_thirteen, data_report=dr_m_thirteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_thirteen, (), res_m_thirteen, data_report=dr_m_thirteen, output_dir=str(folder)
                )
                == []
            )

        # S1: relative clauses on post-PP prior-study subjects ('In prior studies, researchers who ...',
        # 'In \textcite{...}, the authors, who ...') and prior-lit object/PP heads ('\textcite{...} criticized studies that ...',
        # 'Prior work relied on models in which ...') emit JF_METHOD_NO_CLUSTERING while current-study disclosures pass.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, researchers who treated students as independent reported high reliability.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In \\textcite{smith2020}, the authors, who used single-level estimation, reported high reliability.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, models that used single-level estimation overstated precision.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior work relied on models in which students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Earlier research noted bias in models that used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We fit ordinal CFA models that use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies that examined math anxiety motivate our models, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_four_cop_pp_pred_nom_verb_sync_softwrap_srel_serial_clause_wrap_bracket_deferral_and_jf_bridge_curr_and_human_heads(
    tmp_path: Path,
) -> None:
    """Round 44 diff-review regressions: M1..M2 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r44_active"
    with _activate(folder):
        # M1: copular are/were + PP, inline citation before ',', predicate nominals across
        # copular/perfect/intransitive/modal-be VPs, synchronized pl_subj_verbs & past_rel_v_set
        # (prove/proved/became/seemed/made/occur/...), and soft-wrapped can\nbe / can\nhave + long head_lc.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are in the literature motivate this study.",
                "One gap follows. X.\n\nThis gap that is in the literature motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that were in prior studies motivate this study.",
                "One gap follows. X.\n\nThis gap that was in prior studies motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been in the literature motivate this study.",
                "One gap follows. X.\n\nThis gap that has been in the literature motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that become a major problem motivate this study.",
                "One gap follows. X.\n\nThis gap that becomes a major problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have become a major problem motivate this study.",
                "One gap follows. X.\n\nThis gap that has become a major problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have been a major concern motivate this study.",
                "One gap follows. X.\n\nThis gap that has been a major concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a problem motivate this study.",
                "One gap follows. X.\n\nThis gap that is a problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have \\parencite{smith2020}, motivate this study.",
                "One gap follows. X.\n\nThis gap that has \\parencite{smith2020}, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that prove difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that proves difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that proved difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that proved difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that undermine validity and prove difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that undermines validity and proves difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that became difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that became difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that seemed difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that seemed difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that made scores difficult to interpret motivate this study.",
                "One gap follows. X.\n\nThis gap that made scores difficult to interpret motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that occur in practice motivate this study.",
                "One gap follows. X.\n\nThis gap that occurs in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can\nbe tested motivate this study.",
                "One gap follows. X.\n\nThis gap that can\nbe tested motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can\nhave remained difficult to resolve motivate this study.",
                "One gap follows. X.\n\nThis gap that can\nhave remained difficult to resolve motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps, which simultaneously nevertheless disproportionately have consistently made scores unreliable, motivate this study.",
                "One gap follows. X.\n\nThis gap, which nevertheless disproportionately has consistently made scores unreliable, motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: finite deferral/sparsity clauses + ', and <adverb> the configural CFA' and soft-wrapped/bracketed
        # subgroup parentheticals do not override para_cited GRP_SEX.
        res_m_fourteen = json.loads(json.dumps(res))
        res_m_fourteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fourteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fourteen = json.loads(json.dumps(dr))
        dr_m_fourteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_fourteen = _write_run_files(folder, res_m_fourteen, dr_m_fourteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, estimation proved infeasible, and therefore the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, estimation proved infeasible, and therefore the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, small cells collapse, and here the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, small cells collapse, and here the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools ($n =\n42$), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools ($n =\n42$), invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools [n = 42], invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools [n = 42], invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In private schools [n = 42], scalar invariance holds, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In private schools [n = 42], scalar invariance holds, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_fourteen, (), res_m_fourteen, data_report=dr_m_fourteen, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fourteen, data_report=dr_m_fourteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fourteen, data_report=dr_m_fourteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_fourteen, (), res_m_fourteen, data_report=dr_m_fourteen, output_dir=str(folder)
                )
                == []
            )

        # S1: current-study disclosures ('Prior studies also motivate these ... models, which ...',
        # 'Prior studies motivated the present ordinal models, which ...', 'Prior work contrasts with these ... models, which ...')
        # pass JF_METHOD_NO_CLUSTERING while human object heads ('\textcite{...} criticized researchers who ...') emit it.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies also motivate these ordinal CFA models, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies motivated the present ordinal models, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior work contrasts with these single-group models, which treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized researchers who treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_five_pred_nom_homographs_ellip_coord_mv_cold_perf_uncomma_and_dash_deferral_and_jf_long_mods_pub_heads_quant_pp(
    tmp_path: Path,
) -> None:
    """Round 45 diff-review regressions: M1..M2 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r45_active"
    with _activate(folder):
        # M1: predicate-nominal noun/verb homographs ('a serious limit', 'a useful guide',
        # 'a major concern and a threat to validity', 'a major measurement concern in accountability systems',
        # 'open and a major concern'), elliptical/citation-before-comma 'that' clauses followed by
        # coordinated matrix VPs or later sentences, inline citations before PPs, and true-cold timing.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious limit motivate this study.",
                "One gap follows. X.\n\nThis gap that is a serious limit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have become a serious limit motivate this study.",
                "One gap follows. X.\n\nThis gap that has become a serious limit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a useful guide motivate this study.",
                "One gap follows. X.\n\nThis gap that is a useful guide motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a problem limit this study.",
                "One gap follows. X.\n\nThis gap that is a problem limits this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a major concern and a threat to validity motivate this study.",
                "One gap follows. X.\n\nThis gap that is a major concern and a threat to validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a major measurement concern in accountability systems motivate this study.",
                "One gap follows. X.\n\nThis gap that is a major measurement concern in accountability systems motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open and a major concern motivate this study.",
                "One gap follows. X.\n\nThis gap that is open and a major concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have \\parencite{smith2020}, motivate this study and guide our analysis.",
                "One gap follows. X.\n\nThis gap that has \\parencite{smith2020}, motivates this study and guides our analysis.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have \\parencite{smith2020}, motivate this study. Next, A and B hold.",
                "One gap follows. X.\n\nThis gap that has \\parencite{smith2020}, motivates this study. Next, A and B hold.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are not, motivate this study and guide our analysis.",
                "One gap follows. X.\n\nThis gap that is not, motivates this study and guides our analysis.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are \\parencite{smith2020} in the literature motivate this study.",
                "One gap follows. X.\n\nThis gap that is \\parencite{smith2020} in the literature motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: uncommaed clause coordination ('is deferred and the configural CFA...') and paired dash asides
        # ('--- where invariance is deferred ---') do not override para_cited GRP_SEX, while genuine
        # uncommaed positive invariance switches still rebind cleanly.
        res_m_fifteen = json.loads(json.dumps(res))
        res_m_fifteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifteen = json.loads(json.dumps(dr))
        dr_m_fifteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_fifteen = _write_run_files(folder, res_m_fifteen, dr_m_fifteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, invariance is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, invariance is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Invariance across private schools is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Invariance across private schools is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Private-school invariance is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Private-school invariance is deferred and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools --- where invariance is deferred --- the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools --- where invariance is deferred --- the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For sparse private schools, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For sparse private schools, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public and private schools, scalar invariance holds and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public and private schools, scalar invariance holds and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.SCH_SEC.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_fifteen, (), res_m_fifteen, data_report=dr_m_fifteen, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifteen, data_report=dr_m_fifteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifteen, data_report=dr_m_fifteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_fifteen, (), res_m_fifteen, data_report=dr_m_fifteen, output_dir=str(folder)
                )
                == []
            )

        # S1: >= 4 modifiers after 'these'/'the present' in current-study disclosures pass JF_METHOD_NO_CLUSTERING,
        # while publication/method object heads ('articles', 'estimation strategies') and quantified post-PP
        # prior-study subjects ('many applied psychometric researchers who ...') emit it.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies support these single-group unweighted categorical CFA models, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized articles that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies relied on estimation strategies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, many applied psychometric researchers who treated students as independent reported high reliability.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_six_pred_nom_pp_and_homograph_bare_np_bidirectional_uncomma_and_single_dash_deferral_and_jf_reduced_part_pp_and_fitted_in_analysis(
    tmp_path: Path,
) -> None:
    """Round 46 diff-review regressions: M1..M2 and S1."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r46_active"
    with _activate(folder):
        # M1: predicate nominals followed by PPs ('for policy', 'for applied researchers', or unrecognized PPs),
        # homograph matrix verbs + bare object NPs ('limit model fit', 'shape model fit', 'bias parameter estimates'),
        # and past-tense matrix verbs ('undermined model fit').
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious concern for policy motivate this study.",
                "One gap follows. X.\n\nThis gap that is a serious concern for policy motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious concern for applied researchers motivate this study.",
                "One gap follows. X.\n\nThis gap that is a serious concern for applied researchers motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that have become a serious concern for policy motivate this study.",
                "One gap follows. X.\n\nThis gap that has become a serious concern for policy motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that can be a serious concern for policy motivate this study.",
                "One gap follows. X.\n\nThis gap that can be a serious concern for policy motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are open and a serious concern for policy motivate this study.",
                "One gap follows. X.\n\nThis gap that is open and a serious concern for policy motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a problem limit model fit.",
                "One gap follows. X.\n\nThis gap that is a problem limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious problem limit model fit.",
                "One gap follows. X.\n\nThis gap that is a serious problem limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious limit shape model fit.",
                "One gap follows. X.\n\nThis gap that is a serious limit shapes model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a serious concern bias parameter estimates.",
                "One gap follows. X.\n\nThis gap that is a serious concern biases parameter estimates.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a major concern undermined model fit.",
                "One gap follows. X.\n\nThis gap that is a major concern undermined model fit.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp

        # Unrecognized PP noun ('for democracy'): never corrupts singular head noun 'concern' -> 'concerns'.
        unk_pp_in = "Two gaps follow. First, x.\n\nThese two gaps that are a serious concern for democracy motivate this study."
        unk_pp_out, _ = prose_checks.repair_reader_prose_artifacts(unk_pp_in, str(folder), results=res)
        assert "a serious concerns" not in unk_pp_out
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: bidirectional uncommaed clause coordination ('... fails ... and invariance across private schools is deferred',
        # '... and across gender the configural CFA fails ...') and single-dash boundaries ('--- the configural CFA fails...').
        res_m_sixteen = json.loads(json.dumps(res))
        res_m_sixteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_sixteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_sixteen = json.loads(json.dumps(dr))
        dr_m_sixteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_sixteen = _write_run_files(folder, res_m_sixteen, dr_m_sixteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and invariance across private schools is deferred, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and invariance across private schools is deferred, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "but for private schools invariance is deferred, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "but for private schools invariance is deferred, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and invariance across private schools is deferred, so scalar invariance rests on a misfit baseline.",
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and invariance across private schools is deferred, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, invariance is deferred and across gender the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, invariance is deferred and across gender the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For private schools, invariance is deferred --- the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For private schools, invariance is deferred --- the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in, ntex_m_sixteen, (), res_m_sixteen, data_report=dr_m_sixteen, output_dir=str(folder)
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_sixteen, data_report=dr_m_sixteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_sixteen, data_report=dr_m_sixteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1, ntex_m_sixteen, (), res_m_sixteen, data_report=dr_m_sixteen, output_dir=str(folder)
                )
                == []
            )

        # S1: reduced participial/prepositional prior-lit modifiers ('studies treating ...', 'studies using ...',
        # 'models with single-level estimation') emit JF_METHOD_NO_CLUSTERING while current-study
        # 'models fitted in the analysis, which ...' passes cleanly.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies treating students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies using single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies fitted models with single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized papers with independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies, models with single-level estimation overstated precision.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies support the single-group ordinal CFA models fitted in the analysis, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_seven_pred_nom_participle_compound_obj_and_subord_trail_en_dash_and_sparsity_deferral_and_jf_post_prior_lit_and_of_the_study(
    tmp_path: Path,
) -> None:
    """R47 M1, M2, S1: participial/adverbial pred-nom modifiers + bare compound object + trailing subord clause, en-dash & sparsity deferral, and post-m_ind prior-lit PPs."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "run_b71_r_forty_seven"
    folder.mkdir()
    _write_run_files(folder, res, dr)

    # Inactive-registry byte-identity check first
    assert registry_resolver.active() is None
    raw_inact = (
        "Two gaps follow. First, x.\n\n"
        "These two gaps that are a related concern motivate this study."
    )
    out_inact, _ = prose_checks.repair_reader_prose_artifacts(
        raw_inact, str(folder), results=res, data_report=dr
    )
    assert out_inact == raw_inact

    with _activate(folder):
        # M1: participial/adverbial/'only'/'further' modifiers, bare compound-noun objects after
        # abstract head nouns, and trailing subordinate/PP modifiers inside relative clauses.
        m_cases = [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a related concern motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a related concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a documented problem motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a documented problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a shared concern motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a shared concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a further concern motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a further concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are the only problem motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is the only problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a particularly serious problem motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a particularly serious problem motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are an in-depth issue motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is an in-depth issue motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major risk factor motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a major risk factor motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major omission limit model fit.",
                "One gap follows. X.\n\n"
                "This gap that is a major omission limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are an oversight limit test scores.",
                "One gap follows. X.\n\n"
                "This gap that is an oversight limits test scores.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious risk limit model fit.",
                "One gap follows. X.\n\n"
                "This gap that is a serious risk limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious oversight bias point estimates.",
                "One gap follows. X.\n\n"
                "This gap that is a serious oversight biases point estimates.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a problem limit and distort model fit.",
                "One gap follows. X.\n\n"
                "This gap that is a problem limits and distorts model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern when sample sizes are small motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern when sample sizes are small motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a genuine concern because items are ordinal motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a genuine concern because items are ordinal motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a known limit where data are sparse motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a known limit where data are sparse motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious concern for clinical screening motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a serious concern for clinical screening motivates this study.",
            ),
        ]
        for s_in, s_exp in m_cases:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        # M2: intra-word en-dash compounds ('public--private') and post-CFA uncommaed sparsity clauses
        # ('and for private schools sample sizes are small', 'and private schools are too small').
        res_m_seventeen = json.loads(json.dumps(res))
        res_m_seventeen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_seventeen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_seventeen = json.loads(json.dumps(dr))
        dr_m_seventeen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_seventeen = _write_run_files(folder, res_m_seventeen, dr_m_seventeen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For public--private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For public--private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public--private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public--private schools, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and for private schools sample sizes are small, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and for private schools sample sizes are small, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and for private schools sample sizes are small, so scalar invariance rests on a misfit baseline.",
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and for private schools sample sizes are small, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and private schools are too small, so scalar invariance rests on a misfit baseline.",
                "Across gender, the configural CFA fails the RMSEA rule at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and private schools are too small, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_seventeen,
                        (),
                        res_m_seventeen,
                        data_report=dr_m_seventeen,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_seventeen, data_report=dr_m_seventeen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_seventeen, data_report=dr_m_seventeen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_seventeen,
                    (),
                    res_m_seventeen,
                    data_report=dr_m_seventeen,
                    output_dir=str(folder),
                )
                == []
            )

        # S1: post-m_ind prior-lit PPs / passive by-agents emit JF_METHOD_NO_CLUSTERING while
        # current-study 'models of the study, which ...' and 'as in prior studies' pass cleanly.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent by \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Independent observations were assumed in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. When students were treated as independent in prior studies, standard errors were underestimated.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies support the single-group ordinal CFA models of the study, which use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent as in prior studies.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_eight_past_verb_cnp_orel_post_mod_guard_subord_lex_and_correl_both_coord_subgroup_pp_deferral_and_jf_det_post_prior_and_coord_curr(
    tmp_path: Path,
) -> None:
    """R48 M1, M2, S1: past-tense matrix verbs + bare compound objects, orel vs srel post-mod guard, lexical/modal subord trails, correlative both V1 and V2, coordinated subgroup deferral PPs, and determiner/coordinated post-m_ind prior-lit PPs."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "run_b71_r_forty_eight"
    folder.mkdir()
    _write_run_files(folder, res, dr)

    assert registry_resolver.active() is None
    raw_inact = (
        "Two gaps follow. First, x.\n\n"
        "These two gaps both motivate and guide our study."
    )
    out_inact, _ = prose_checks.repair_reader_prose_artifacts(
        raw_inact, str(folder), results=res, data_report=dr
    )
    assert out_inact == raw_inact

    with _activate(folder):
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern undermined test scores in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern undermined test scores in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major omission limited model fit in prior studies.",
                "One gap follows. X.\n\n"
                "This gap that is a major omission limited model fit in prior studies.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious problem distorted point estimates across groups.",
                "One gap follows. X.\n\n"
                "This gap that is a serious problem distorted point estimates across groups.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious concern drove model selection in prior studies.",
                "One gap follows. X.\n\n"
                "This gap that is a serious concern drove model selection in prior studies.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have become a major concern undermined test scores in our sample.",
                "One gap follows. X.\n\n"
                "This gap that has become a major concern undermined test scores in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers face in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers face in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers mask when sample sizes are small motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers mask when sample sizes are small motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious concern about fairness motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a serious concern about fairness motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a serious concern regarding fairness motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a serious concern regarding fairness motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern when researchers ignore clustering motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern when researchers ignore clustering motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern because models assume normality motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern because models assume normality motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern when sample sizes can vary motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern when sample sizes can vary motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both motivate and guide our study.",
                "One gap follows. X.\n\n"
                "This gap both motivates and guides our study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both limit and distort model fit.",
                "One gap follows. X.\n\n"
                "This gap both limits and distorts model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both bias estimates and limit model fit.",
                "One gap follows. X.\n\n"
                "This gap both biases estimates and limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both undermine validity and limit model fit.",
                "One gap follows. X.\n\n"
                "This gap both undermines validity and limits model fit.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        # M2: coordinated subgroup deferral PPs ('For native and immigrant groups', 'For native or immigrant groups',
        # 'Across public and private school strata', 'In public and private school subgroups').
        res_m_eighteen = json.loads(json.dumps(res))
        res_m_eighteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_eighteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_eighteen["measurement_results"]["P6_invariance"]["IMMIG"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_eighteen["measurement_results"]["P6_invariance"]["IMMIG"]["steps"][0]["fit"]["rmsea"] = 0.165
        dr_m_eighteen = json.loads(json.dumps(dr))
        dr_m_eighteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
            "IMMIG": {
                "registry_codebook_codes": {
                    "1": "Native student",
                    "2": "Immigrant student",
                }
            },
        }
        ntex_m_eighteen = _write_run_files(folder, res_m_eighteen, dr_m_eighteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For native and immigrant groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For native and immigrant groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For native or immigrant groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For native or immigrant groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For public-school and private-school groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For public-school and private-school groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public and private school strata, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public and private school strata, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In public and private school subgroups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In public and private school subgroups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In native or immigrant students, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "In native or immigrant students, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.IMMIG.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_eighteen,
                        (),
                        res_m_eighteen,
                        data_report=dr_m_eighteen,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_eighteen, data_report=dr_m_eighteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_eighteen, data_report=dr_m_eighteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_eighteen,
                    (),
                    res_m_eighteen,
                    data_report=dr_m_eighteen,
                    output_dir=str(folder),
                )
                == []
            )

        # S1: determiner/quantifier/possessive/citation-qualified post-m_ind prior-lit PPs emit
        # JF_METHOD_NO_CLUSTERING while coordinated current-study scopes ('in prior studies and in this study',
        # 'in prior studies and here') pass cleanly.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in the prior study.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in a prior study.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in most prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in their earlier study.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in the published report of \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Independent observations were assumed in these prior analyses.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was adopted in the study by \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies and in this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in prior studies and here.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent by \\textcite{smith2020} and in the present study.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_forty_nine_general_cnp_pl_orel_subj_correl_both_contact_rel_coord_intro_pp_deferral_and_jf_coord_curr_clause_guard(
    tmp_path: Path,
) -> None:
    """R49 M1, M2, S1: general bare compound objects after past/homograph matrix verbs, plural agentive object-relative subjects, correlative both vs contact-rel both NP1 and NP2, coordinated/modified pre-comma intro deferral PPs and uncommaed trailing deferral clauses, and clause-bounded coord_curr_post_re in JF_METHOD_NO_CLUSTERING."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "run_b71_r_forty_nine"
    folder.mkdir()
    _write_run_files(folder, res, dr)

    assert registry_resolver.active() is None
    raw_inact = (
        "Two gaps follow. First, x.\n\n"
        "These two gaps that both motivate and shape our study warrant attention."
    )
    out_inact, _ = prose_checks.repair_reader_prose_artifacts(
        raw_inact, str(folder), results=res, data_report=dr
    )
    assert out_inact == raw_inact

    with _activate(folder):
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern undermined model validity in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern undermined model validity in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern undermined model calibration in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern undermined model calibration in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern undermined estimate precision in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern undermined estimate precision in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern inflated bias magnitudes in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern inflated bias magnitudes in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern distorted structure coefficients in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern distorted structure coefficients in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor limit model validity in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor limits model validity in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major concern persisted in practice.",
                "One gap follows. X.\n\n"
                "This gap that is a major concern persisted in practice.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers observe in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers observe in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers avoid in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers avoid in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers debate in the literature motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers debate in the literature motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that model builders observe in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that model builders observe in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers and teachers observe in classrooms motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers and teachers observe in classrooms motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both test developers and lead authors ignore motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both test developers and lead authors ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both test scores and support levels reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both test scores and support levels reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both test scores and support levels reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both test scores and support levels reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both motivate and guide our study warrant attention.",
                "One gap follows. X.\n\n"
                "This gap that both motivates and guides our study warrants attention.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps, which both limit and distort model fit, warrant attention.",
                "One gap follows. X.\n\n"
                "This gap, which both limits and distorts model fit, warrants attention.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both motivate and shape our study.",
                "One gap follows. X.\n\n"
                "This gap both motivates and shapes our study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both guide and frame our analysis.",
                "One gap follows. X.\n\n"
                "This gap both guides and frames our analysis.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern when subgroups overlap motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern when subgroups overlap motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a legitimate concern when estimates diverge motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a legitimate concern when estimates diverge motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        res_m_nineteen = json.loads(json.dumps(res))
        res_m_nineteen["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_nineteen["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_nineteen["measurement_results"]["P6_invariance"]["IMMIG"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_nineteen["measurement_results"]["P6_invariance"]["IMMIG"]["steps"][0]["fit"]["rmsea"] = 0.165
        dr_m_nineteen = json.loads(json.dumps(dr))
        dr_m_nineteen["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
            "IMMIG": {
                "registry_codebook_codes": {
                    "1": "Native student",
                    "2": "Immigrant student",
                }
            },
        }
        ntex_m_nineteen = _write_run_files(folder, res_m_nineteen, dr_m_nineteen)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For native students and for immigrant students, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For native students and for immigrant students, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across public school groups and across private school groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Across public school groups and across private school groups, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For immigrant students without complete background data, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For immigrant students without complete background data, invariance is deferred, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across gender, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and invariance across public school and private school subgroups is deferred.",
                "Across gender, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and invariance across public school and private school subgroups is deferred.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Across gender, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea} "
                "and native and immigrant sample sizes are too small.",
                "Across gender, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea} "
                "and native and immigrant sample sizes are too small.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_nineteen,
                        (),
                        res_m_nineteen,
                        data_report=dr_m_nineteen,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_nineteen, data_report=dr_m_nineteen
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_nineteen, data_report=dr_m_nineteen
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_nineteen,
                    (),
                    res_m_nineteen,
                    data_report=dr_m_nineteen,
                    output_dir=str(folder),
                )
                == []
            )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and our study fits ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and this study fits ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and the present study fits ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and in this study we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies, and here we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies and our study fits ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in prior studies and in this study, we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in both prior studies and this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in prior studies, in \\textcite{smith2020}, and in this study.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_fifty_ed_noun_factor_cnp_rboth_two_word_obj_orel_find_whereas_converge_pooled_and_jf_mod_pp(
    tmp_path: Path,
) -> None:
    """Round fifty M1, M2, S1: -ed predicate nouns and factor/reason bare compound objects before adverbs/citations, rboth with multi-word V1 objects vs both NP1 and NP2 object relatives, orel find/detect/cite/interpret, whereas/while and failed-to-converge vs pooled single-group guards, and trailing modifier PPs plus 260-char window in JF_METHOD_NO_CLUSTERING."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "run_b71_r_fifty"
    folder.mkdir()
    _write_run_files(folder, res, dr)

    assert registry_resolver.active() is None
    raw_inact = (
        "Two gaps follow. First, x.\n\n"
        "These two gaps that both motivate our study and shape our analysis warrant attention."
    )
    out_inact, _ = prose_checks.repair_reader_prose_artifacts(
        raw_inact, str(folder), results=res, data_report=dr
    )
    assert out_inact == raw_inact

    with _activate(folder):
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a pressing need undermined model validity in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a pressing need undermined model validity in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a pressing need inflated bias magnitudes in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a pressing need inflated bias magnitudes in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor limit model validity substantially.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor limits model validity substantially.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor limit model validity \\parencite{smith2020}.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor limits model validity \\parencite{smith2020}.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor bias rest scores in DIF analyses.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor biases rest scores in DIF analyses.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor obscure stem wording in survey items.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor obscures stem wording in survey items.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor concern lead authors in this field.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor concerns lead authors in this field.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a major factor limit shape parameters in our sample.",
                "One gap follows. X.\n\n"
                "This gap that is a major factor limits shape parameters in our sample.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a primary reason limit model validity substantially.",
                "One gap follows. X.\n\n"
                "This gap that is a primary reason limits model validity substantially.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are a latent factor model motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is a latent factor model motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both motivate our study and shape our analysis warrant attention.",
                "One gap follows. X.\n\n"
                "This gap that both motivates our study and shapes our analysis warrants attention.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both motivate our study warrant attention.",
                "One gap follows. X.\n\n"
                "This gap that motivates our study warrants attention.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both test scores and mean differences reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both test scores and mean differences reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both test scores and yield curves reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both test scores and yield curves reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both test scores and factor loadings reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both test scores and factor loadings reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps, which both test scores and mean differences reflect, motivate this study.",
                "One gap follows. X.\n\n"
                "This gap, which both test scores and mean differences reflect, motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both test developers and school principals ignore motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both test developers and school principals ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps motivate our study and shape our analysis.",
                "One gap follows. X.\n\n"
                "This gap motivates our study and shapes our analysis.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers find in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers find in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that prior studies find motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that prior studies find motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that test developers detect in practice motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that test developers detect in practice motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that prior papers cite motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that prior papers cite motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that analysts interpret cautiously motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that analysts interpret cautiously motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        res_m_twenty = json.loads(json.dumps(res))
        res_m_twenty["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_twenty["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        res_m_twenty["measurement_results"]["P6_invariance"]["IMMIG"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_twenty["measurement_results"]["P6_invariance"]["IMMIG"]["steps"][0]["fit"]["rmsea"] = 0.165
        dr_m_twenty = json.loads(json.dumps(dr))
        dr_m_twenty["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
            "IMMIG": {
                "registry_codebook_codes": {
                    "1": "Native student",
                    "2": "Immigrant student",
                }
            },
        }
        ntex_m_twenty = _write_run_files(folder, res_m_twenty, dr_m_twenty)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "Whereas across school sector metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across school sector metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline, "
                "whereas across school sector metric invariance fails.",
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline, "
                "whereas across school sector metric invariance fails.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "For native students and for immigrant students, invariance failed to converge, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "For native students and for immigrant students, invariance failed to converge, and the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In the pooled sample of male and female students, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "In the pooled sample of male and female students, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In the full sample of male and female students, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "In the full sample of male and female students, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
            (
                "Gender invariance starts from a configural model with RMSEA "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, and scalar invariance holds across gender. "
                "For female and male students combined, the configural model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea} before grouping.",
                "For female and male students combined, the single-group ordinal model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea} before grouping.",
            ),
            (
                "Gender invariance starts from a configural model with RMSEA "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, and scalar invariance holds across gender. "
                "For female and male students, the configural model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "For female and male students, the single-group ordinal model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_twenty,
                        (),
                        res_m_twenty,
                        data_report=dr_m_twenty,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_twenty, data_report=dr_m_twenty
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_twenty, data_report=dr_m_twenty
            )
            assert og1 == og2
            assert g_exp_sub in og1
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_twenty,
                    (),
                    res_m_twenty,
                    data_report=dr_m_twenty,
                    output_dir=str(folder),
                )
                == []
            )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies and in this study across all models.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in prior studies and in this study under WLSMV.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in prior studies and here for all CFA models.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was routinely assumed for ordinal survey items in most prior psychometric studies, in the study by \\textcite{smith2020}, and in this study we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies, and in this study across all models we fit ordinal CFA.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing


def test_b71_diff_review_round_fifty_one_correl_both_obj_and_orel_post_mid_cpred_pooled_rebind_deferred_para_groups_and_jf_mod_pp_guard(
    tmp_path: Path,
) -> None:
    """Round fifty-one diff-review regressions: correlative both objects/clauses, pooled single-group rebind guard, deferred subgroup paragraph isolation, and Method clustering coordination guards."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_one_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that limit both model fit and score validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that limits both model fit and score validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that undermine both model fit and score validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that undermines both model fit and score validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that address both test bias and model misfit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that addresses both test bias and model misfit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that affect both item fit and scale reliability motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that affects both item fit and scale reliability motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that limit both model fit and test reliability motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that limits both model fit and test reliability motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both model fit and test information reflect undermined our analysis.",
                "One gap follows. X.\n\n"
                "This gap that both model fit and test information reflect undermined our analysis.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both model fit and support levels reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both model fit and support levels reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both model fit and test information reflect motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both model fit and test information reflect motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both male and female students show motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both male and female students show motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both the ordinal model and the numeric model share motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both the ordinal model and the numeric model share motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both prior work and current practice ignore motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both prior work and current practice ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are open, unresolved in international large-scale survey research "
                "(see prior psychometric documentation on multi-group estimation), untested across ordinal "
                "measurement frameworks, and a major concern motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is open, unresolved in international large-scale survey research "
                "(see prior psychometric documentation on multi-group estimation), untested across ordinal "
                "measurement frameworks, and a major concern motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are both open and unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is both open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that can both bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that can both bias estimates and limit model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps motivate model checks and shape score validity in our sample.",
                "One gap follows. X.\n\n"
                "This gap motivates model checks and shapes score validity in our sample.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        res_m_fifty_one = json.loads(json.dumps(res))
        res_m_fifty_one["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_one["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_one = json.loads(json.dumps(dr))
        dr_m_fifty_one["grouping_level_counts"] = {
            "GRP_SEX": {"1": 1200, "2": 1180},
            "SCH_SEC": {"1": 2338, "2": 42},
        }
        dr_m_fifty_one["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
        }
        ntex_m_fifty_one = _write_run_files(folder, res_m_fifty_one, dr_m_fifty_one)
        for g_in, g_exp_sub in [
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). "
                "In the pooled sample of male and female students before invariance testing, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
                "In the pooled sample of male and female students before invariance testing, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}.",
            ),
            (
                "In the pooled sample of all students before multi-group invariance testing, the configural model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "In the pooled sample of all students before multi-group invariance testing, the single-group ordinal model yields RMSEA "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}.",
            ),
            (
                "Ignoring group membership, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance is tested separately.",
                "Ignoring group membership, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance is tested separately.",
            ),
            (
                "Across gender, scalar invariance holds. For private schools, invariance is deferred. "
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "while for private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2} students) invariance is deferred. "
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Scalar invariance holds across gender "
                "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "while for private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2} students) invariance is deferred. "
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Taken together, across gender the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, while scalar invariance holds.",
                "Taken together, across gender the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, while scalar invariance holds.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_one,
                        (),
                        res_m_fifty_one,
                        data_report=dr_m_fifty_one,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_one, data_report=dr_m_fifty_one
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_one, data_report=dr_m_fifty_one
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"\nIN : {g_in}\nGOT: {og1}\nEXP: {g_exp_sub}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_one,
                    (),
                    res_m_fifty_one,
                    data_report=dr_m_fifty_one,
                    output_dir=str(folder),
                )
                == []
            )

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies and in this study across gender scalar invariance held.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies, in \\textcite{smith2020}, and in this study across gender scalar invariance held.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies and in this study under WLSMV ordinal CFA ran in R.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent both in prior studies and by \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies, and in this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies, as well as in this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies and in this study, across all models.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


def test_b71_diff_review_round_fifty_two_correl_orel_caus_comp_either_neither_fast_defer_pooled_rebind_intro_subord_and_jf_adv_either_cma_and(
    tmp_path: Path,
) -> None:
    """Round fifty-two diff-review regressions: correlative object/causative/complement/either/neither relative clauses, linear-time defer info, full-sample rebind guard, intro-subordinate deferral attachment, and Method clustering adverbial/either/comma-after-and guards."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_two_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both model fit and score validity undermine motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both model fit and score validity undermine motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both test scores and model fit undermine motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both test scores and model fit undermine motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps both model fit and score validity undermine motivate this study.",
                "One gap follows. X.\n\n"
                "This gap both model fit and score validity undermine motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both model fit and test scores distort motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both model fit and test scores distort motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that help both researchers and practitioners assess validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that helps both researchers and practitioners assess validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that make both researchers and practitioners question validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that makes both researchers and practitioners question validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that leave both model fit and score validity uncertain motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that leaves both model fit and score validity uncertain motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that can be both open and unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that can be both open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have been both open and unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has been both open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have become both open and unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has become both open and unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are either open or unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is either open or unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that can either bias estimates or limit model fit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that can either bias estimates or limit model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that address neither test bias nor model misfit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that addresses neither test bias nor model misfit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that are neither open nor unresolved motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that is neither open nor unresolved motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that limit both the large-scale ordinal model and the numeric model motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that limits both the large-scale ordinal model and the numeric model motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        res_m_fifty_two = json.loads(json.dumps(res))
        res_m_fifty_two["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_two["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_two = json.loads(json.dumps(dr))
        dr_m_fifty_two["grouping_level_counts"] = {
            "GRP_SEX": {"1": 1200, "2": 1180},
            "SCH_SEC": {"1": 2338, "2": 42},
        }
        dr_m_fifty_two["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
        }
        ntex_m_fifty_two = _write_run_files(folder, res_m_fifty_two, dr_m_fifty_two)

        for g_in, g_exp_sub in [
            (
                "In the full sample of male and female students, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
                "In the full sample of male and female students, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
            ),
            (
                "In the overall sample, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance across gender is tested next.",
                "In the overall sample, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance across gender is tested next.",
            ),
            (
                "Across gender, scalar invariance holds. Although private schools are included in the survey, invariance across school sector is deferred. "
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across public and private schools metric invariance fails, the configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls and "
                "\\val{data_report.grouping_level_counts.GRP_SEX.2} boys), scalar invariance holds, "
                "whereas because private schools have \\val{data_report.grouping_level_counts.SCH_SEC.2} students, invariance is deferred. "
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Although scalar invariance holds across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), "
                "for private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2} students) invariance is deferred. "
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails the RMSEA rule at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_two,
                        (),
                        res_m_fifty_two,
                        data_report=dr_m_fifty_two,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_two, data_report=dr_m_fifty_two
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_two, data_report=dr_m_fifty_two
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"\nIN : {g_in}\nGOT: {og1}\nEXP: {g_exp_sub}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_two,
                    (),
                    res_m_fifty_two,
                    data_report=dr_m_fifty_two,
                    output_dir=str(folder),
                )
                == []
            )

        prose_checks._B71_DEFER_INFO_CACHE.clear()
        for stress_tex, expect_single_group in [
            (
                ("For private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2}), invariance is deferred, " * 320)[:29500]
                + "and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                False,
            ),
            (
                ("For private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2}), invariance is deferred, " * 295)
                + "and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                True,
            ),
            (
                (
                    "For private schools "
                    + (", item " * 2500)
                    + ("(\\val{data_report.grouping_level_counts.SCH_SEC.2}) " * 60)
                    + "is deferred. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline."
                )[:30500],
                True,
            ),
        ]:
            t0 = time.perf_counter()
            st_out, _ = prose_checks.repair_reader_prose_artifacts(
                stress_tex, str(folder), results=res_m_fifty_two, data_report=dr_m_fifty_two
            )
            dt_s = time.perf_counter() - t0
            assert dt_s < 0.20, f"stress_tex took {dt_s:.3f}s"
            if expect_single_group:
                assert "\\val{results.measurement_results.P3_cfa.fit.rmsea}" in st_out

        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies and in this study across gender models fit well.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used in prior studies and in this study across waves items functioned equivalently.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent either in prior studies or by \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in either prior studies or \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies and, in this study, across all models.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in prior studies, and, in this study, across all models.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


def test_b71_diff_review_round_fifty_three_perf_caus_correl_help_main_either_neither_fast_next_break_disc_trail_subord_defer_analytic_sample_and_jf_neither_either_tok_bound(
    tmp_path: Path,
) -> None:
    """Round fifty-three diff-review regressions: perfect/modal-perfect causatives, correlative both/either help VPs, main/contact either/neither, fast uncommaed break index, discourse/trailing subordinate deferral propagation, full analytic sample guard, and Method clustering token-bound/neither/either guards."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_three_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have helped both researchers and practitioners assess validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has helped both researchers and practitioners assess validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have helped researchers assess validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has helped researchers assess validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that had helped researchers assess validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that had helped researchers assess validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that can have helped researchers assess validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that can have helped researchers assess validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have made researchers question validity motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has made researchers question validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have let researchers compare groups motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has let researchers compare groups motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that have failed to converge motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that has failed to converge motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that both help researchers assess validity and limit model fit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that both helps researchers assess validity and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps that either help researchers assess validity or limit model fit motivate this study.",
                "One gap follows. X.\n\n"
                "This gap that either helps researchers assess validity or limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps either bias estimates or limit model fit.",
                "One gap follows. X.\n\n"
                "This gap either biases estimates or limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps neither bias estimates nor limit model fit.",
                "One gap follows. X.\n\n"
                "This gap neither biases estimates nor limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps address neither test bias nor model fit.",
                "One gap follows. X.\n\n"
                "This gap addresses neither test bias nor model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps either test developers or teachers ignore motivate this study.",
                "One gap follows. X.\n\n"
                "This gap either test developers or teachers ignore motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\n"
                "These two gaps neither prior studies nor recent reviews address motivate this study.",
                "One gap follows. X.\n\n"
                "This gap neither prior studies nor recent reviews address motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(
                s_in, str(folder), results=res, data_report=dr
            )
            o2, _ = prose_checks.repair_reader_prose_artifacts(
                o1, str(folder), results=res, data_report=dr
            )
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"
            assert o2 == o1

        assert max(len(k) for k in prose_checks._B71_STEP17_CACHE) < 28000

        res_m_fifty_three = json.loads(json.dumps(res))
        res_m_fifty_three["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_three["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_three = json.loads(json.dumps(dr))
        dr_m_fifty_three["grouping_level_counts"] = {
            "GRP_SEX": {"1": 1200, "2": 1180},
            "SCH_SEC": {"1": 2338, "2": 42},
        }
        dr_m_fifty_three["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                }
            },
        }
        ntex_m_fifty_three = _write_run_files(folder, res_m_fifty_three, dr_m_fifty_three)

        for g_in, g_exp_sub in [
            (
                "Across gender, scalar invariance holds. However, although private schools are included in the survey, invariance across school sector is deferred. "
                "Whereas across public and private schools metric invariance fails, the configural CFA fails at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across public and private schools metric invariance fails, the configural CFA fails at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender, scalar invariance holds. Although invariance across private schools is substantively important, invariance across school sector is deferred. "
                "Whereas across public and private schools metric invariance fails, the configural CFA fails at "
                "\\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "Whereas across public and private schools metric invariance fails, the configural CFA fails at "
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Although invariance across private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2}) was planned, invariance testing is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Invariance across school sector is deferred, although private schools have \\val{data_report.grouping_level_counts.SCH_SEC.2} students. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The configural CFA fails at \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            ),
            (
                "In the full analytic sample, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
                "In the full analytic sample, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
            ),
            (
                "In the complete sample, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
                "In the complete sample, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
            ),
            (
                "In the undivided analytic sample, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
                "In the undivided analytic sample, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_three,
                        (),
                        res_m_fifty_three,
                        data_report=dr_m_fifty_three,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_three, data_report=dr_m_fifty_three
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_three, data_report=dr_m_fifty_three
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"\nIN : {g_in}\nGOT: {og1}\nEXP: {g_exp_sub}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_three,
                    (),
                    res_m_fifty_three,
                    data_report=dr_m_fifty_three,
                    output_dir=str(folder),
                )
                == []
            )

        prose_checks._B71_DEFER_INFO_CACHE.clear()
        t0_sw = time.perf_counter()
        sw_stress = (
            ("For private schools in the survey " * 800)
            + "is deferred and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline."
        )[:30500]
        sw_out, _ = prose_checks.repair_reader_prose_artifacts(
            sw_stress, str(folder), results=res_m_fifty_three, data_report=dr_m_fifty_three
        )
        dt_sw = time.perf_counter() - t0_sw
        assert dt_sw < 0.20, f"sw_stress took {dt_sw:.3f}s"
        assert "\\val{results.measurement_results.P3_cfa.fit.rmsea}" in sw_out

        code_k = "JF_METHOD_NO_CLUSTERING"
        t0_jf = time.perf_counter()
        jf_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (
                "Single-level estimation is used in prior studies and, in this study, across all ordinal measurement models, for all survey waves, ZZZZ. "
                * 220
            )
            + "\n\\section{Results}\nX."
        )[:31000]
        jf_st_res = journal_format.check_journal_format(jf_stress)
        dt_jf = time.perf_counter() - t0_jf
        assert dt_jf < 0.20, f"jf_stress took {dt_jf:.3f}s"
        assert code_k in jf_st_res.codes

        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent neither in prior studies nor by \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent in neither prior studies nor \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used neither in prior studies nor in \\textcite{smith2020}.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Independent observations were neither assumed nor used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is neither appropriate nor defensible.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used either in prior studies or in this study.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used both in prior studies and in this study.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


# ---------------------------------------------------------------------------
# 69. Diff Review Round 54: correlative object NPs + plural-det 'both' + rboth modal/do,
#     verdict-preserving although/while deferral + focus-adv subordinators + U.S. sample,
#     JF -ly ReDoS + disjunctive either/neither/only + inline coord, & battery 'only' ReDoS
# ---------------------------------------------------------------------------


def test_b71_diff_review_round_fifty_four_correl_obj_np_plural_both_rboth_mod_verdict_subord_us_sample_jf_ly_disj_only_inline_and_battery_only_redos(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_four_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        # M1: main-clause correlative object NPs ('both teacher training and support systems',
        # 'either motivation or support systems'), plural-determiner 'both items/the items/our models' + V2,
        # two-VP after correlative object NP, and rboth before modal/do in relative clauses.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both teacher training and support systems.",
                "One gap follows. X.\n\nThis gap addresses both teacher training and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address either motivation or support systems.",
                "One gap follows. X.\n\nThis gap addresses either motivation or support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both teacher training and support systems and limit model fit.",
                "One gap follows. X.\n\nThis gap addresses both teacher training and support systems and limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps bias both items and test the model.",
                "One gap follows. X.\n\nThis gap biases both items and tests the model.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps bias both the items and test the model.",
                "One gap follows. X.\n\nThis gap biases both the items and tests the model.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps affect both groups and shape our study.",
                "One gap follows. X.\n\nThis gap affects both groups and shapes our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps affect both our models and test the hypothesis.",
                "One gap follows. X.\n\nThis gap affects both our models and tests the hypothesis.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both items and support systems.",
                "One gap follows. X.\n\nThis gap addresses both items and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both can bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both can bias estimates and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that either can bias estimates or limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that either can bias estimates or limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that neither can bias estimates nor limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that neither can bias estimates nor limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both do not bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both does not bias estimates and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that either do not bias estimates or limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that either does not bias estimates or limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both biases estimates and limits model fit motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: verdict-preserving 'although'/'while' clauses alongside deferred clauses,
        # focus-adverb 'Even when' + trailing ', while'/', whereas' deferral propagation,
        # and 'entire U.S. student sample' single-group pooled guard.
        res_m_fifty_four = json.loads(json.dumps(res))
        res_m_fifty_four["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_four["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_four = json.loads(json.dumps(dr))
        dr_m_fifty_four["grouping_level_counts"]["SCH_SEC"] = {"1": 1800, "2": 22}
        dr_m_fifty_four["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_fifty_four = _write_run_files(folder, res_m_fifty_four, dr_m_fifty_four)

        for g_in, g_exp_sub in [
            (
                "Although across gender scalar invariance holds, invariance across school sector is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Invariance across school sector is deferred, although across gender scalar invariance holds. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender, scalar invariance holds. Although metric invariance across private schools fails, "
                "strict invariance across school sector is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Invariance across school sector is deferred, while private schools have only "
                "\\val{data_report.grouping_level_counts.SCH_SEC.2} students. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Invariance across school sector is deferred, whereas private schools have only "
                "\\val{data_report.grouping_level_counts.SCH_SEC.2} students. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Even when private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2}) are included, "
                "invariance testing is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "In the entire U.S. student sample, the configural model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}, while scalar invariance holds across gender.",
                "In the entire U.S. student sample, the single-group ordinal model yields CFI "
                "\\val{results.measurement_results.P3_cfa.fit.cfi}",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_four,
                        (),
                        res_m_fifty_four,
                        data_report=dr_m_fifty_four,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_four, data_report=dr_m_fifty_four
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_four, data_report=dr_m_fifty_four
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"Expected {g_exp_sub!r} in {og1!r}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_four,
                    (),
                    res_m_fifty_four,
                    data_report=dr_m_fifty_four,
                    output_dir=str(folder),
                )
                == []
            )

        # M3: JF_METHOD_NO_CLUSTERING -ly ReDoS (< 0.15s on 30.5 KB), disjunctive 'either in this study or ...',
        # 'is/were therefore neither ... nor', 'only/solely in prior studies', and inline coordinated scope.
        code_k = "JF_METHOD_NO_CLUSTERING"
        t0_jf_ly = time.perf_counter()
        jf_ly_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ("Prior studies fit single-level estimation is " + ("widely " * 15) + "used ZZZZ. ") * 185
            + "\n\\section{Results}\nX."
        )[:30500]
        jf_ly_res = journal_format.check_journal_format(jf_ly_stress)
        dt_jf_ly = time.perf_counter() - t0_jf_ly
        assert dt_jf_ly < 0.15, f"jf_ly_stress took {dt_jf_ly:.3f}s"
        assert code_k in jf_ly_res.codes

        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used either in this study or in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent either in this study or in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students are treated as independent in either this study or prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is therefore neither appropriate nor defensible.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Independent observations were therefore neither assumed nor used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent only in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used solely in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in either prior studies or this study were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in prior studies and in this study were treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in both prior studies and this study were treated as independent.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        # M4: _b71_is_instrument_battery 'only' repeated stress < 0.05s single / < 0.15s 30.5 KB.
        t0_bat1 = time.perf_counter()
        bat_one, _ = prose_checks.repair_pipeline_vocabulary(
            ("only " * 19) + "ZZZ completed a, measurement battery."
        )
        dt_bat1 = time.perf_counter() - t0_bat1
        assert dt_bat1 < 0.05, f"bat_one took {dt_bat1:.3f}s"
        assert "measurement battery" in bat_one
        t0_bat = time.perf_counter()
        bat_stress = (("only " * 15 + "ZZZ completed a, measurement battery. ") * 280)[:30500]
        bat_out, _ = prose_checks.repair_pipeline_vocabulary(bat_stress)
        dt_bat = time.perf_counter() - t0_bat
        assert dt_bat < 0.15, f"bat_stress took {dt_bat:.3f}s"
        assert "measurement battery" in bat_out


# ---------------------------------------------------------------------------
# 70. Diff Review Round 55: partitive & nested correlative object NPs + focus/pass + rboth -s adv,
#     para_cited verdict preservation + While/Whereas intro subord & 3-clause deferral propagation,
#     JF scope/freq adverbs + throughout + standard/has been + distributive either, & _b70 ReDoS
# ---------------------------------------------------------------------------


def test_b71_diff_review_round_fifty_five_partitive_nested_correl_focus_pass_rboth_adv_para_verdict_while_three_span_jf_freq_throughout_distributive_and_b70_redos(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_five_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: partitive 'both of'/'either of' + noun homograph, multi-coordinate / nested correlative object NPs,
        # 'focus'/'pass' verbs, and '-s' adverbs ('always', 'sometimes') after 'both' in relative clauses.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both of the items and support systems.",
                "One gap follows. X.\n\nThis gap addresses both of the items and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both of the items and guide policies.",
                "One gap follows. X.\n\nThis gap addresses both of the items and guide policies.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address either of the items or support systems.",
                "One gap follows. X.\n\nThis gap addresses either of the items or support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address prior studies and both teacher training and support systems.",
                "One gap follows. X.\n\nThis gap addresses prior studies and both teacher training and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both teacher training or instruction and support systems.",
                "One gap follows. X.\n\nThis gap addresses both teacher training or instruction and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address either motivation and effort or support systems.",
                "One gap follows. X.\n\nThis gap addresses either motivation and effort or support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps focus on validity and limit model fit.",
                "One gap follows. X.\n\nThis gap focuses on validity and limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both focus on validity and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both focuses on validity and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both pass the test and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both passes the test and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both always bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both always biases estimates and limits model fit motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both always can bias estimates and limit model fit motivate this study.",
                "One gap follows. X.\n\nThis gap that both always can bias estimates and limits model fit motivates this study.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp
        for pat_s in prose_checks._B71_STEP17_CACHE:
            assert len(pat_s) < 28000

        # M2: para_cited grouping_level_counts alongside prose verdict on SCH_SEC,
        # 'While <verdict>, <hyphenated-group> invariance is deferred', and
        # 3-clause 'While <deferred-group>, <verdict> and <deferred>' deferral propagation.
        res_m_fifty_five = json.loads(json.dumps(res))
        res_m_fifty_five["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_five["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_five = json.loads(json.dumps(dr))
        dr_m_fifty_five["grouping_level_counts"]["SCH_SEC"] = {"1": 1800, "2": 22}
        dr_m_fifty_five["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {
                "registry_codebook_codes": {
                    "1": "Public school",
                    "2": "Private school",
                    "3": "Catholic school",
                }
            },
        }
        ntex_m_fifty_five = _write_run_files(folder, res_m_fifty_five, dr_m_fifty_five)

        for g_in, g_exp_sub in [
            (
                "Across gender (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls), scalar invariance holds. "
                "Although metric invariance across private schools fails, strict invariance across school sector is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}",
            ),
            (
                "Across gender, scalar invariance holds. "
                "While metric invariance across private schools fails, school-sector invariance is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. "
                "Although metric invariance across private schools fails, strict invariance across school sector is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}",
            ),
            (
                "Across gender, scalar invariance holds. "
                "While private schools (\\val{data_report.grouping_level_counts.SCH_SEC.2}) are included, "
                "invariance across gender holds and school-sector invariance is deferred. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_five,
                        (),
                        res_m_fifty_five,
                        data_report=dr_m_fifty_five,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_five, data_report=dr_m_fifty_five
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_five, data_report=dr_m_fifty_five
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"Expected {g_exp_sub!r} in {og1!r}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_five,
                    (),
                    res_m_fifty_five,
                    data_report=dr_m_fifty_five,
                    output_dir=str(folder),
                )
                == []
            )

        # M3: JF_METHOD_NO_CLUSTERING scope/frequency adverbs ('primarily', 'traditionally', 'largely'),
        # inline 'throughout prior studies', 'is standard/used for ... either ... or',
        # 'has been neither ... nor' / 'has been rejected', and distributive 'either'.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used primarily in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used primarily in prior studies and in this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent traditionally in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent largely in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students throughout prior studies were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is standard either in this study or in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used for ordinal items either in this study or in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation has been neither assumed nor used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation has been rejected in this study.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students in either public or private schools were treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used in either wave for CFA or GRM.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        # M4: _B70_INCOMPLETE_SUBORD_HEAD_RE and _b70_clause_is_negated ReDoS freedom (< 0.05s single, < 0.25s 30.5 KB).
        for label_r, single_r, stress_r in [
            (
                "incomp_head",
                "Although items cannot "
                + ("in x only " * 18)
                + "Z, item sample sizes ranged from \\val{results.measurement_results.P1_ctt.items.0.n_used} to \\val{results.measurement_results.P1_ctt.items.0.n_used}.",
                (
                    (
                        "Although items cannot "
                        + ("in x only " * 16)
                        + "Z, item sample sizes ranged from \\val{results.measurement_results.P1_ctt.items.0.n_used} to \\val{results.measurement_results.P1_ctt.items.0.n_used}. "
                    )
                    * 100
                )[:30500],
            ),
            (
                "neg_head",
                "Although it fails "
                + ("in x only " * 18)
                + "Z, however, only between \\val{results.measurement_results.P1_ctt.items.0.n_used} and \\val{results.measurement_results.P1_ctt.items.0.n_used}.",
                (
                    (
                        "Although it fails "
                        + ("in x only " * 16)
                        + "Z, however, only between \\val{results.measurement_results.P1_ctt.items.0.n_used} and \\val{results.measurement_results.P1_ctt.items.0.n_used}. "
                    )
                    * 100
                )[:30500],
            ),
            (
                "aonly_fullmatch",
                "non-administration routing. Although items hold, however, "
                + ("aonly" * 12)
                + "txe the student questionnaire administered a six-item scale to the national sample.",
                (
                    "non-administration routing. "
                    + (
                        "Although items hold, however, "
                        + ("aonly" * 10)
                        + "txe the student questionnaire administered a six-item scale to the national sample. "
                    )
                    * 185
                )[:30500],
            ),
        ]:
            t0_one = time.perf_counter()
            _, _ = prose_checks.repair_reader_prose_artifacts(single_r, str(folder), results=res)
            dt_one = time.perf_counter() - t0_one
            assert dt_one < 0.05, f"{label_r} single took {dt_one:.3f}s"
            t0_big = time.perf_counter()
            _, _ = prose_checks.repair_reader_prose_artifacts(stress_r, str(folder), results=res)
            dt_big = time.perf_counter() - t0_big
            assert dt_big < 0.25, f"{label_r} 30.5 KB took {dt_big:.3f}s"


# ---------------------------------------------------------------------------
# 71. Diff Review Round 56: compound NP 'support systems' non-corruption + past_rel_v_set
#     ('focused'/'passed') + 'both <V1> and <V2> <3-word cnp>' + single-VP 'both [always] bias'
#     + 'that are a problem/focus matter in', GLC macro-masking & paren/conditional verdict
#     guards in _b71_defer_info / _b71_resolve_invariance_group, distributive 'either ... or'
#     & 'almost exclusively' / 'most often' / 'sometimes' in JF, & prior_lit_tail_opt ReDoS
# ---------------------------------------------------------------------------


def test_b71_diff_review_round_fifty_six_support_systems_past_focus_correl_cnp_pred_nom_matter_glc_mask_paren_cond_jf_distrib_either_deg_adv_and_tail_redos(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_six_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: compound NP 'support systems' non-corruption, past_rel_v_set ('focused', 'passed', 'bypassed'),
        # 'both motivate/shape and limit overall model fit', 'that both shape our study and limit model fit',
        # single-VP 'both [always] bias', and 'that are a problem/major focus matter in practice'.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps address both the reliability and validity of scores and support systems.",
                "One gap follows. X.\n\nThis gap addresses both the reliability and validity of scores and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address validity and support systems.",
                "One gap follows. X.\n\nThis gap addresses validity and support systems.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address validity and support systems and limit model fit.",
                "One gap follows. X.\n\nThis gap addresses validity and support systems and limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that focused on validity motivate this study.",
                "One gap follows. X.\n\nThis gap that focused on validity motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that passed initial screening motivate this study.",
                "One gap follows. X.\n\nThis gap that passed initial screening motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that bypassed invariance checks motivate this study.",
                "One gap follows. X.\n\nThis gap that bypassed invariance checks motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both motivate and limit overall model fit.",
                "One gap follows. X.\n\nThis gap both motivates and limits overall model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both shape and limit overall model fit.",
                "One gap follows. X.\n\nThis gap both shapes and limits overall model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both shape our study and limit model fit motivate model comparisons.",
                "One gap follows. X.\n\nThis gap that both shapes our study and limits model fit motivates model comparisons.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both limit bias and distort scores shape model fit.",
                "One gap follows. X.\n\nThis gap that both limits bias and distorts scores shapes model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both bias estimates.",
                "One gap follows. X.\n\nThis gap biases estimates.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both always bias estimates.",
                "One gap follows. X.\n\nThis gap always biases estimates.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a problem matter in practice.",
                "One gap follows. X.\n\nThis gap that is a problem matters in practice.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that are a major focus matter in practice.",
                "One gap follows. X.\n\nThis gap that is a major focus matters in practice.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"

        # M2: GLC macro-token masking & contrastive While in _b71_defer_info, plus parenthetical deferral
        # and conditional/interrogative ('If'/'whether') guards in _b71_resolve_invariance_group.
        res_m_fifty_six = json.loads(json.dumps(res))
        res_m_fifty_six["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_six["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_six = json.loads(json.dumps(dr))
        dr_m_fifty_six["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        dr_m_fifty_six["grouping_level_counts"] = {
            "GRP_SEX": {"1": 2100, "2": 2090},
            "SCH_SEC": {"1": 3980, "2": 210},
        }
        ntex_m_fifty_six = _write_run_files(folder, res_m_fifty_six, dr_m_fifty_six)
        for g_in, g_exp_sub in [
            (
                "While female students (\\val{data_report.grouping_level_counts.GRP_SEX.1}) are analyzed, "
                "scalar invariance holds and private-school cell counts are too small. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "While female and male students (\\val{data_report.grouping_level_counts.GRP_SEX.1} girls) are balanced, "
                "school-sector invariance is deferred. Scalar invariance holds, and "
                "the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "scalar invariance holds (whereas for private schools, invariance is deferred). "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "scalar invariance holds. If metric invariance across private schools holds, group means are comparable. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
                "scalar invariance holds. Because private schools have small cell sizes, "
                "whether metric invariance across school sector holds remains open. "
                "The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, "
                "so scalar invariance rests on a misfit baseline.",
                "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.0.fit.rmsea}",
            ),
        ]:
            assert (
                len(
                    released_facts.claim_number_conflict_findings(
                        g_in,
                        ntex_m_fifty_six,
                        (),
                        res_m_fifty_six,
                        data_report=dr_m_fifty_six,
                        output_dir=str(folder),
                    )
                )
                == 1
            )
            og1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_six, data_report=dr_m_fifty_six
            )
            og2, _ = prose_checks.repair_reader_prose_artifacts(
                og1, str(folder), results=res_m_fifty_six, data_report=dr_m_fifty_six
            )
            assert og1 == og2
            assert g_exp_sub in og1, f"Expected {g_exp_sub!r} in {og1!r}"
            assert (
                released_facts.claim_number_conflict_findings(
                    og1,
                    ntex_m_fifty_six,
                    (),
                    res_m_fifty_six,
                    data_report=dr_m_fifty_six,
                    output_dir=str(folder),
                )
                == []
            )

        # M3: distributive 'either <prep> <A> or <prep> <B>' & 'is either WLSMV or ML',
        # plus 'almost exclusively', 'most often', 'sometimes', and 'always' before 'in prior studies'.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used either in the primary CFA or in the sensitivity check.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is used either under WLSMV or under MLR.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students either in public schools or in private schools were treated as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is either unweighted WLSMV or unweighted ML in this study.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is either avoided or rejected.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used almost exclusively in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used most often in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was used sometimes in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students were treated as independent always in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Students almost exclusively in prior studies were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        # M4: prior_lit_tail_opt ' and x' * 13 Fibonacci ReDoS freedom (< 0.05s 10x, < 0.25s 30.5 KB).
        tail_mid = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ("Prior studies of y" + (" and x" * 13) + " ZZZ treated students as independent. ") * 10
            + "\n\\section{Results}\nX."
        )
        t0_tail1 = time.perf_counter()
        jf_t1 = journal_format.check_journal_format(tail_mid)
        dt_t1 = time.perf_counter() - t0_tail1
        assert dt_t1 < 0.05, f"tail_mid 10x took {dt_t1:.3f}s"
        assert code_k in jf_t1.codes

        tail_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ("Prior studies of y" + (" and x" * 13) + " ZZZ treated students as independent. ") * 223
            + "\n\\section{Results}\nX."
        )[:30500]
        t0_tail = time.perf_counter()
        jf_ts = journal_format.check_journal_format(tail_stress)
        dt_ts = time.perf_counter() - t0_tail
        assert dt_ts < 0.25, f"tail_stress 30.5 KB took {dt_ts:.3f}s"
        assert code_k in jf_ts.codes


def test_b71_diff_review_round_fifty_seven_contact_both_all_orel_bare_cnp_rboth_two_verbs_verdict_prior_even_if_although_paren_jf_either_critique_deg_used_and_para_prior_redos(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_seven_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: contact object relative clauses starting with 'both'/'all', bare compound NPs
        # ('support structures', 'yield curves'), and m_srel2_cand is None guard at line 5746.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps both test developers ignore motivate our study.",
                "One gap follows. X.\n\nThis gap both test developers ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both prior studies ignore motivate our study.",
                "One gap follows. X.\n\nThis gap both prior studies ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps all prior studies ignore motivate our study.",
                "One gap follows. X.\n\nThis gap all prior studies ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address validity and support structures.",
                "One gap follows. X.\n\nThis gap addresses validity and support structures.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address validity and yield curves.",
                "One gap follows. X.\n\nThis gap addresses validity and yield curves.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps address validity and support structures and limit model fit.",
                "One gap follows. X.\n\nThis gap addresses validity and support structures and limits model fit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both limit validity and distort scores also motivate this study.",
                "One gap follows. X.\n\nThis gap that both limits validity and distorts scores also motivates this study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both shape theory and limit inference motivate targeted checks.",
                "One gap follows. X.\n\nThis gap that both shapes theory and limits inference motivates targeted checks.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"

        # M2: comparative/framing prior-lit & 'even if' verdicts vs 'Although', parenthesized group deferral,
        # 'sufficient' generic token, pooled parentheticals, and speculative 'may hold'.
        res_m_fifty_seven = json.loads(json.dumps(res))
        res_m_fifty_seven["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_seven["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_seven = json.loads(json.dumps(dr))
        dr_m_fifty_seven["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        dr_m_fifty_seven["grouping_level_counts"] = {
            "GRP_SEX": {"1": 2100, "2": 2090},
            "SCH_SEC": {"1": 3980, "2": 210},
        }
        ntex_m_fifty_seven = _write_run_files(folder, res_m_fifty_seven, dr_m_fifty_seven)
        for g_in, g_exp_sub in [
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Across school sector, scalar invariance holds unlike in prior studies. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Consistent with prior studies, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Across school sector, metric invariance holds even if residual variances differ. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "The single-group ordinal CFA",
            ),
            (
                "Although female and male students are balanced, school-sector invariance is deferred. Scalar invariance holds, and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "P6_invariance.GRP_SEX.steps.0.fit.rmsea",
            ),
            (
                "While female students (\\val{data_report.grouping_level_counts.GRP_SEX.1}) are balanced, subgroup invariance (across private schools) is deferred. Scalar invariance holds, and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "P6_invariance.GRP_SEX.steps.0.fit.rmsea",
            ),
            (
                "While female and male students (\\val{data_report.grouping_level_counts.GRP_SEX.1}) have sufficient power, private schools lack sufficient cases. Scalar invariance holds, and the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}.",
                "P6_invariance.GRP_SEX.steps.0.fit.rmsea",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds (with public and private schools pooled). The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "P6_invariance.GRP_SEX.steps.0.fit.rmsea",
            ),
            (
                "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. In larger samples, scalar invariance across private schools may hold. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
                "P6_invariance.GRP_SEX.steps.0.fit.rmsea",
            ),
        ]:
            go1, _ = prose_checks.repair_reader_prose_artifacts(g_in, str(folder), results=res_m_fifty_seven)
            go2, _ = prose_checks.repair_reader_prose_artifacts(go1, str(folder), results=res_m_fifty_seven)
            assert go1 == go2
            assert g_exp_sub in go1, f"\nIN : {g_in}\nGOT: {go1}\nEXP: {g_exp_sub}"

        # M3: 'either understates ... or inflates ...', 'can either understate ...', and 'was most/very/quite often used in prior studies'.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation either understates standard errors or inflates Type I error.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation can either understate standard errors or bias inference.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is either discouraged or rejected.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was most often used in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation was very often used in prior studies.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation has most often been used in prior studies.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        # M4: O(N) paragraph invariance profile (< 0.25s at 30.5 KB) & fast prior-lit window matching (< 0.30s at 30.5 KB).
        p_inv_stress = (
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. "
            + "".join(
                f"Across public, charter, parochial, and private schools ({idx_p}), the configural CFA fails at \\val{{results.measurement_results.P3_cfa.fit.rmsea}}. "
                for idx_p in range(210)
            )
        )[:30500]
        t0_pi = time.perf_counter()
        pi_out, _ = prose_checks.repair_reader_prose_artifacts(p_inv_stress, str(folder), results=res_m_fifty_seven)
        dt_pi = time.perf_counter() - t0_pi
        assert dt_pi < 0.25, f"p_inv_stress repair took {dt_pi:.3f}s"
        assert "P6_invariance.SCH_SEC.steps.0.fit.rmsea" in pi_out
        t0_pc = time.perf_counter()
        _ = released_facts.claim_number_conflict_findings(
            p_inv_stress, ntex_m_fifty_seven, (), res_m_fifty_seven, data_report=dr_m_fifty_seven, output_dir=str(folder)
        )
        dt_pc = time.perf_counter() - t0_pc
        assert dt_pc < 0.35, f"p_inv_stress conflict check took {dt_pc:.3f}s"

        jf_pl_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("Prior work of a b c d e f g h " * 6 + "Z single-level fit. ") * 152)
            + "\n\\section{Results}\nX."
        )[:30500]
        t0_jp = time.perf_counter()
        jf_ps = journal_format.check_journal_format(jf_pl_stress)
        dt_jp = time.perf_counter() - t0_jp
        assert dt_jp < 0.15, f"jf_pl_stress took {dt_jp:.3f}s"
        assert code_k in jf_ps.codes


def test_b71_diff_review_round_fifty_eight_both_all_coord_orel_coord_vp_sv_intro_verdict_clauses_jf_still_then_either_crit_and_semi_clause_prior_redos(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_eight_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: both/all object relative clauses with coordinated relative VPs + coordinated matrix VPs vs N+N compound nouns.
        for s_in, s_exp in [
            (
                "Two gaps follow. First, x.\n\nThese two gaps both test developers ignore and omit motivate our study.",
                "One gap follows. X.\n\nThis gap both test developers ignore and omit motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps all test developers ignore and omit motivate our study.",
                "One gap follows. X.\n\nThis gap all test developers ignore and omit motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both test developers ignore and omit motivate our study.",
                "One gap follows. X.\n\nThis gap that both test developers ignore and omit motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that all test developers ignore and omit motivate our study.",
                "One gap follows. X.\n\nThis gap that all test developers ignore and omit motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps all prior studies note and ignore motivate our study.",
                "One gap follows. X.\n\nThis gap all prior studies note and ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps both prior studies note and ignore motivate our study.",
                "One gap follows. X.\n\nThis gap both prior studies note and ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps that both prior studies note and ignore motivate our study.",
                "One gap follows. X.\n\nThis gap that both prior studies note and ignore motivates our study.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps remain open and demand attention.",
                "One gap follows. X.\n\nThis gap remains open and demands attention.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps motivate our study and address validity.",
                "One gap follows. X.\n\nThis gap motivates our study and addresses validity.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps motivate our study and guide practice.",
                "One gap follows. X.\n\nThis gap motivates our study and guides practice.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps motivate our study and support validity.",
                "One gap follows. X.\n\nThis gap motivates our study and supports validity.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps bias estimates and yield misfit.",
                "One gap follows. X.\n\nThis gap biases estimates and yields misfit.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps bias estimates and limit comparisons.",
                "One gap follows. X.\n\nThis gap biases estimates and limits comparisons.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps remain open and hold implications for policy.",
                "One gap follows. X.\n\nThis gap remains open and holds implications for policy.",
            ),
            (
                "Two gaps follow. First, x.\n\nThese two gaps shape item parameters and limit theorems.",
                "One gap follows. X.\n\nThis gap shapes item parameters and limit theorems.",
            ),
        ]:
            o1, _ = prose_checks.repair_reader_prose_artifacts(s_in, str(folder), results=res)
            o2, _ = prose_checks.repair_reader_prose_artifacts(o1, str(folder), results=res)
            assert o1 == o2
            assert o1 == s_exp, f"\nIN : {s_in}\nGOT: {o1}\nEXP: {s_exp}"

        # M2: introductory Despite/Without/Even if/Because/modified prior studies & trailing as in/consistent with/in line with.
        res_m_fifty_eight = json.loads(json.dumps(res))
        res_m_fifty_eight["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_eight["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_eight = json.loads(json.dumps(dr))
        dr_m_fifty_eight["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        dr_m_fifty_eight["grouping_level_counts"] = {
            "GRP_SEX": {"1": 2100, "2": 2090},
            "SCH_SEC": {"1": 3980, "2": 210},
        }
        ntex_m_fifty_eight = _write_run_files(folder, res_m_fifty_eight, dr_m_fifty_eight)
        for g_in in [
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Despite unequal group sizes, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Without post-hoc modifications, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Even if residual variances differ, metric invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Because item thresholds align, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Consistent with prior studies of mathematics anxiety, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Across school sector, scalar invariance holds as in prior studies. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Across school sector, scalar invariance holds consistent with prior studies. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Across school sector, scalar invariance holds in line with prior studies. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Despite unequal sizes across public and private schools, scalar invariance holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
        ]:
            go1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_eight, data_report=dr_m_fifty_eight
            )
            go2, _ = prose_checks.repair_reader_prose_artifacts(
                go1, str(folder), results=res_m_fifty_eight, data_report=dr_m_fifty_eight
            )
            assert go1 == go2
            assert "The single-group ordinal CFA" in go1, f"\nIN : {g_in}\nGOT: {go1}"

        # M3: prior-lit 'and still' / 'and then' / 'still' & multi-word 'is either <VP> or rejected'.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies used convenience samples and still treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies fit CFA models and then treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies still treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is either discouraged in psychometric work or rejected.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Single-level estimation is either used in sensitivity checks or rejected.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        # M4: O(N) semicolon-clause 30 KB invariance resolution (< 0.25s) & forward pl_starts prior-lit (< 0.15s).
        semi_inv = (
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds; "
            + ("across public and private schools, the configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}; " * 260)
        )[:30000]
        t0_si = time.perf_counter()
        si_out, _ = prose_checks.repair_reader_prose_artifacts(
            semi_inv, str(folder), results=res_m_fifty_eight, data_report=dr_m_fifty_eight
        )
        dt_si = time.perf_counter() - t0_si
        assert dt_si < 0.25, f"semi_inv repair took {dt_si:.3f}s"
        assert "P6_invariance.SCH_SEC.steps.0.fit.rmsea" in si_out
        t0_sc = time.perf_counter()
        _ = released_facts.claim_number_conflict_findings(
            semi_inv,
            ntex_m_fifty_eight,
            (),
            res_m_fifty_eight,
            data_report=dr_m_fifty_eight,
            output_dir=str(folder),
        )
        dt_sc = time.perf_counter() - t0_sc
        assert dt_sc < 0.35, f"semi_inv conflict check took {dt_sc:.3f}s"

        jf_fwd_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("Prior work used " + ("prior work of a b c d e f g h i j k l m n Z " * 2) + "and single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX."
        )
        t0_jf = time.perf_counter()
        jf_fs = journal_format.check_journal_format(jf_fwd_stress)
        dt_jf = time.perf_counter() - t0_jf
        assert dt_jf < 0.15, f"jf_fwd_stress took {dt_jf:.3f}s"
        assert code_k in jf_fs.codes


def test_b71_diff_review_round_fifty_nine_jf_curr_subj_prior_obj_and_models_redos_plus_coord_intro_verdict_and_rel_to_model(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_fifty_nine_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: current-study subjects citing prior work as objects pass JF_METHOD_NO_CLUSTERING,
        # while relative-clause/active prior-study disclosures still flag, and 5x Z 'models' 30 KB runs < 0.15s.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies of mathematics anxiety and treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies of mathematics anxiety and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior work on ordinal CFA and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. This study follows earlier analyses of PISA scales and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow \\textcite{smith2020} on ordinal CFA and treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies treating students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. This study extends prior studies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of mathematics anxiety use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        for m_stress in (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ((("Prior work of a b c d e f g h i j k l m n Z " * 5) + "models single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX.",
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("The team cited " + ("prior work of a b c d e f g h i j k l m n Z " * 5) + "models single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX.",
        ):
            t0_ms = time.perf_counter()
            _ = journal_format.check_journal_format(m_stress)
            dt_ms = time.perf_counter() - t0_ms
            assert dt_ms < 0.15, f"m_stress took {dt_ms:.3f}s"

        # M2: uncommaed ', and despite ...' / '; but without ...' intro verdict clauses & 'relative to the metric model across school sector'.
        res_m_fifty_nine = json.loads(json.dumps(res))
        res_m_fifty_nine["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_fifty_nine["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_fifty_nine = json.loads(json.dumps(dr))
        dr_m_fifty_nine["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        dr_m_fifty_nine["grouping_level_counts"] = {
            "GRP_SEX": {"1": 2100, "2": 2090},
            "SCH_SEC": {"1": 3980, "2": 210},
        }
        _write_run_files(folder, res_m_fifty_nine, dr_m_fifty_nine)
        for g_in in [
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds, and despite unequal group sizes, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds, and consistent with prior studies, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds; but without post-hoc modifications, scalar invariance across school sector holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Scalar invariance holds relative to the metric model across school sector. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across gender (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), scalar invariance holds. Scalar invariance holds compared with the configural model across school sector. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
        ]:
            go1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_fifty_nine, data_report=dr_m_fifty_nine
            )
            go2, _ = prose_checks.repair_reader_prose_artifacts(
                go1, str(folder), results=res_m_fifty_nine, data_report=dr_m_fifty_nine
            )
            assert go1 == go2
            assert "The single-group ordinal CFA" in go1, f"\nIN : {g_in}\nGOT: {go1}"


def test_b71_diff_review_round_sixty_atomic_prior_lit_tail_curr_subj_rel_clause_and_fronted_subord_subgroup_verdicts(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)

        # M1: atomic prior_lit_tail_opt (< 0.15s at 30 KB with 5x Z + that/and) + current-study subjects
        # whose prior-study object carries a relative clause before a coordinated present-tense current-study VP.
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that examined mathematics anxiety and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow an earlier study that analyzed adolescent anxiety and treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We extend prior work that focused on item fit and treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. This study extends prior studies that examined mathematics anxiety and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. This study extends prior studies that examine mathematics anxiety and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow an earlier study that examines adolescent anxiety and treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. This study extends prior studies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that used ordinal CFA and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that used ordinal CFA and treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        for m_stress in (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ((("that prior work of a b c d e f g h i j k l m n Z " * 5) + "used CFA and single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX.",
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("We cited " + ("prior work of a b c d e f g h i j k l m n Z " * 5) + "that used CFA and single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX.",
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + ((("Prior work of a b c d e f g h i j k l m n Z " * 5) + "that used CFA and single-level fit. ") * 300)[:29919]
            + "\n\\section{Results}\nX.",
        ):
            t0_ms = time.perf_counter()
            jf_ms = journal_format.check_journal_format(m_stress)
            dt_ms = time.perf_counter() - t0_ms
            assert dt_ms < 0.15, f"m_stress took {dt_ms:.3f}s"
            assert code_k in jf_ms.codes

        # M2: fronted verbless subgroup PPs after whereas/while/although (', whereas across public and private schools, scalar invariance fails').
        res_m_sixty = json.loads(json.dumps(res))
        res_m_sixty["measurement_results"]["P6_invariance"]["SCH_SEC"] = json.loads(
            json.dumps(res["measurement_results"]["P6_invariance"]["GRP_SEX"])
        )
        res_m_sixty["measurement_results"]["P6_invariance"]["SCH_SEC"]["steps"][0]["fit"]["rmsea"] = 0.161
        dr_m_sixty = json.loads(json.dumps(dr))
        dr_m_sixty["value_labels"] = {
            "GRP_SEX": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "SCH_SEC": {"registry_codebook_codes": {"1": "Public school", "2": "Private school"}},
        }
        dr_m_sixty["grouping_level_counts"] = {
            "GRP_SEX": {"1": 2100, "2": 2090},
            "SCH_SEC": {"1": 3980, "2": 210},
        }
        _write_run_files(folder, res_m_sixty, dr_m_sixty)
        for g_in in [
            "Across Female and Male students (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), scalar invariance holds, whereas across public and private schools, scalar invariance fails. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
            "Across Female and Male students (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), scalar invariance holds, while across public and private schools, metric invariance holds. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so metric invariance rests on a misfit baseline.",
            "Across Female and Male students (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), scalar invariance holds; although across public and private schools, scalar invariance fails. The configural CFA fails at \\val{results.measurement_results.P3_cfa.fit.rmsea}, so scalar invariance rests on a misfit baseline.",
        ]:
            go1, _ = prose_checks.repair_reader_prose_artifacts(
                g_in, str(folder), results=res_m_sixty, data_report=dr_m_sixty
            )
            go2, _ = prose_checks.repair_reader_prose_artifacts(
                go1, str(folder), results=res_m_sixty, data_report=dr_m_sixty
            )
            assert go1 == go2
            assert "The single-group ordinal CFA" in go1, f"\nIN : {g_in}\nGOT: {go1}"


def test_b71_diff_review_round_sixty_one_jf_in_which_intro_pp_post_subj_and_compound_obj_heads(
    tmp_path: Path,
) -> None:
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_one_active"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        code_k = "JF_METHOD_NO_CLUSTERING"
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of survey data in which students were treated as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior work on adolescent anxiety under which single-level estimation was used.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies of mathematics anxiety, in which classrooms were unmodeled, treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies of mathematics anxiety, researchers used ordinal CFA and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. In prior studies of mathematics anxiety, the authors used ordinal CFA and treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized survey studies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized model specifications that used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies relied on survey models that used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies relied on model specifications with single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized survey-based studies that treated students as independent.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        intro_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("In prior studies of y" + (", x" * 14) + ", researchers used single-level fit. ") * 220)[:29919]
            + "\n\\section{Results}\nX."
        )
        t0_is = time.perf_counter()
        jf_is = journal_format.check_journal_format(intro_stress)
        dt_is = time.perf_counter() - t0_is
        assert dt_is < 0.25, f"intro_stress took {dt_is:.3f}s"
        assert code_k in jf_is.codes


def test_b71_diff_review_round_sixty_two_jf_participial_obj_heads_rel_subj_np_and_adverb_redos(
    tmp_path: Path,
) -> None:
    """Test 77 (R62 M1): non-atomic prior_lit_obj_head_only preserves participial/3-noun object NPs, prior_lit_rel_past_v_re handles relative-clause subject NPs without false positives, and 14x typically stays < 0.25s at 30 KB."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_two_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies assuming survey weights and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized papers reporting model fit and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized articles employing survey designs and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies adopting model constraints and single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies modeling survey respondents as independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies viewing survey units as independent observations.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Prior studies relied on model fit evaluations that used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. \\textcite{smith2020} criticized studies of survey models that used single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies of survey data in which students were treated as independent and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior work on anxiety under which classrooms were unmodeled and treats students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies where students were treated as independent and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that researchers conducted in schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that the author conducted in schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that analyze pooled data and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which pooled models ignore school nesting and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the author cites published papers and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"

        adv_stress = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (("We build on prior studies that " + ("typically " * 14) + "ignore nesting and use single-level fit. ") * 145)[:29900]
            + "\n\\section{Results}\nX."
        )
        t0_adv = time.perf_counter()
        jf_adv = journal_format.check_journal_format(adv_stress)
        dt_adv = time.perf_counter() - t0_adv
        assert dt_adv < 0.25, f"adv_stress took {dt_adv:.3f}s"
        assert code_k in jf_adv.codes


def test_b71_diff_review_round_sixty_three_jf_transitive_past_ed_litcite_rel_subj_used_and_coord_fit(
    tmp_path: Path,
) -> None:
    """Test 78 (R63 M1): active transitive -ed verbs (applied/pooled/sampled/selected/observed), 4-letter 'used', litcite/analyses/reports relative subjects, and 'and fit / model ... as / also treat' current-study VPs."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_three_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that applied CFA and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that pooled data and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that sampled schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that selected students and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that standardized scores and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior authors who applied CFA and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that applied the model and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We follow prior studies that observed item fit and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which researchers applied IRT and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that \\textcite{smith2020} conducted in schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which analyses treated students as independent and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that prior analyses conducted in schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that used convenience samples and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which researchers used ML and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which students were treated as independent and fit single-level models.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which classrooms were unmodeled and model students as independent observations.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that examined anxiety and also treat students as independent.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that applied researchers conduct in schools and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which sampled schools lack weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the author reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


def test_b71_diff_review_round_sixty_four_jf_sing_subj_homographs_data_exceed_and_inner_rel_number(
    tmp_path: Path,
) -> None:
    """Test 79 (R64 M1): non-human singular subjects before reports/models + -ed object modifiers, plural data and present-tense exceed/proceed/succeed, and inner relative-clause subject number agreement."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_four_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the study reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the paper reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the article reports pooled estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the analysis reports standardized scores and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which prior research reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that the study reports weighted by school size and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the study models nested students and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the paper models pooled data and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the author typically reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which pooled data lack school ids and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that exceed sample cutoffs and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which the author reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which researchers ignore school nesting and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior literature in which sampled schools lack weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior literature that applied researchers conduct in schools and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the study design lacked school weights and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the study samples lacked school weights and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the survey reports examined anxiety and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the data model assumed independence and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that exceeded sample cutoffs and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which researchers ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the study reports weighted estimates and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


def test_b71_diff_review_round_sixty_five_jf_inner_pres_verbs_reg_pl_nouns_pp_pronouns_embed_and_skip_until(
    tmp_path: Path,
) -> None:
    """Test 80 (R65 M1): explicit _rel_inner_pres_pl_v_words, general _rel_reg_pl_noun_tok + post-nominal PPs, pronoun/modifier/embed guards, and skip_rel_subj_until on inner_{pl,3sg}_pres."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_five_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for jtex, exp_missing in [
            # All 23 R65 M1 concrete reproductions
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that reports model fit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which prior research reports the sample size and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports the sample size and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey measures school anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the review studies student anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which the item responses lack weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which the survey instruments lack school weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which research teams ignore school nesting and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which student characteristics predict anxiety and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which the survey samples in rural areas lack weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which student groups across countries lack weights and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that these research teams conduct in schools and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which student responses can vary widely and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which psychometricians ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which the sociologists ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which researchers in that field ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which students in public schools lack school ids and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which both ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that \\textcite{smith2020} reports in schools and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies where prior authors ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which they report weighted estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which it reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports biased estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which weighted estimates lack school adjustments and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that embed items in booklets and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            # Additional adversarial positive/negative controls
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports model fit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey measures test anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which prior research lacks weight adjustments and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which student responses can vary widely and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies that \\textcite{smith2020} report in schools and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior work on surveys that ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies of a model that ignores school nesting and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior work by scholars who ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which mathematics achievement predicts dropout and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which polytomous items lack thresholds and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which estimates from prior surveys were unweighted and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"


def test_b71_diff_review_round_sixty_six_jf_pure_verbs_homographs_pp_boundaries_endpos_and_rel_eval_cache(
    tmp_path: Path,
) -> None:
    """Test 81 (R66 M1): pure vs homograph present-tense verb partitioning, singular-noun homograph guards, PP verb/plural boundaries, m_hn endpos, and 30 KB rel_eval_cache bound."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_six_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for jtex, exp_missing in [
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that documents model fit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that yields score estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that covers test design and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that notes sample limitations and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that targets test anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work that links scale scores and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the questionnaire measures test anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey measures test performance and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports model misfit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the survey reports sample attrition and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the estimator models score variance and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the study documents model fit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the model reduces score bias and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which ordinal estimation yields model misfit and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which \\textcite{smith2020} may ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which researchers in national surveys adjust weighted estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which models for ordinal items yield biased estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which samples from public schools include unweighted cases and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the study yields biased estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which survey data yield biased estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which researchers in that field document biased estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that psychometric theory motivates and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that empirical evidence supports and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which researchers distort score estimates and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which unweighted models inflate standard errors and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which data limit model estimates and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which these survey reports model test anxiety and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which these survey reports model test anxiety and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which \\textcite{smith2020} and colleagues may ignore school nesting and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which the questionnaire measures test anxiety and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which the survey samples in rural areas lack weights and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies that model school effects and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies that model school effects and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis extends prior studies in which students in rural schools of that state lack weights and uses single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies in which researchers in national samples pooled school data and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the author in that study reports weighted estimates and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We build on prior studies that school climate shapes and use single-level estimation.\n\\section{Results}\nX.",
                False,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. We cite prior studies in which aggregate scores correlate strongly and use single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
            (
                "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. Our analysis cites prior work in which the manual guides model selection and uses single-level estimation.\n\\section{Results}\nX.",
                True,
            ),
        ]:
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {jtex}: expected {exp_missing}"
        stress_30kb = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (
                "We build on prior work on prior studies of past research in which the rural public school of state a b c d e f zzz and use single-level fit. "
                * 350
            )[:29900]
            + "\n\\section{Results}\nX."
        )
        t0 = time.perf_counter()
        _ = journal_format.check_journal_format(stress_30kb)
        assert (time.perf_counter() - t0) < 0.25


def test_b71_diff_review_round_sixty_seven_jf_token_classifier_cold_30kb_correct_affect_homographs_and_unlisted_verbs(
    tmp_path: Path,
) -> None:
    """Test 82 (R67 M1): O(k) relative-clause token classifier, correct/affect & model-fit/that-report homographs, unlisted 3sg verbs, and <0.50s re.purge() cold 30 KB bound."""
    res = _demo_results()
    dr = _demo_data_report()
    folder = tmp_path / "r_sixty_seven_active"
    code_k = "JF_METHOD_NO_CLUSTERING"
    with _activate(folder):
        _write_run_files(folder, res, dr)
        for sent, exp_missing in [
            ("Our analysis extends prior studies in which correct models ignore school nesting and uses single-level estimation.", False),
            ("Our analysis extends prior studies in which the correct models ignore school nesting and uses single-level estimation.", False),
            ("We build on prior studies in which the correct model used ML and use single-level estimation.", False),
            ("We build on prior studies that the correct model motivated and use single-level estimation.", False),
            ("We build on prior studies in which the correct model ignores school nesting and use single-level estimation.", False),
            ("We build on prior studies in which researchers with the correct model used ML and use single-level estimation.", False),
            ("Our analysis extends prior studies in which the affect items lack weights and uses single-level estimation.", False),
            ("We build on prior studies in which negative affect predicted dropout and use single-level estimation.", False),
            ("We build on prior studies in which negative affect predicts test anxiety and use single-level estimation.", False),
            ("We build on prior studies in which measures of negative affect used ML and use single-level estimation.", False),
            ("We build on prior studies that negative affect motivates and use single-level estimation.", False),
            ("Our analysis extends prior studies that negative affect motivates and uses single-level estimation.", False),
            ("Our analysis extends prior studies that school climate shapes and uses single-level estimation.", False),
            ("Our analysis extends prior studies that model fit motivates and uses single-level estimation.", False),
            ("We cite prior studies in which researchers correct standard errors and use single-level estimation.", True),
            ("Our analysis extends prior studies in which researchers correct standard errors and uses single-level estimation.", False),
            ("We cite prior studies in which school contexts affect test anxiety and use single-level estimation.", True),
            ("Our analysis extends prior studies in which school contexts affect test anxiety and uses single-level estimation.", False),
            ("Our analysis cites prior work that corrects standard errors and uses single-level estimation.", True),
            ("Our analysis cites prior work that affects test anxiety and uses single-level estimation.", True),
            ("Our analysis cites prior work that exhibits model misfit and uses single-level estimation.", True),
            ("Our analysis cites prior work that displays score estimates and uses single-level estimation.", True),
            ("Our analysis cites prior work that overlooks sample weights and uses single-level estimation.", True),
            ("Our analysis cites prior work that neglects school weights and uses single-level estimation.", True),
            ("Our analysis cites prior work that handles sample weights and uses single-level estimation.", True),
            ("Our analysis cites prior work that suffers model misfit and uses single-level estimation.", True),
            ("Our analysis cites prior work in which the study exhibits model misfit and uses single-level estimation.", True),
            ("Our analysis cites prior work in which the paper overlooks sample weights and uses single-level estimation.", True),
            ("We cite prior studies in which data exhibit ceiling effects and use single-level estimation.", True),
            ("We cite prior studies in which children exhibit test scores and use single-level estimation.", True),
            ("Our analysis extends prior studies in which researchers neglect school nesting and uses single-level estimation.", False),
            ("Our analysis extends prior studies in which researchers overlook school nesting and uses single-level estimation.", False),
            ("Our analysis extends prior studies in which items exhibit ceiling effects and uses single-level estimation.", False),
            ("Our analysis cites prior work that mischaracterizes model misfit and uses single-level estimation.", True),
            ("We build on prior work that mischaracterizes model misfit and use single-level estimation.", False),
            ("Our analysis cites prior work in which the study downplays sample weights and uses single-level estimation.", True),
            ("We build on prior studies in which the study downplays sample weights and use single-level estimation.", False),
            ("Our analysis extends prior studies in which model fit indices ignore nesting and uses single-level estimation.", False),
            ("Our analysis extends prior studies in which the authors of that report ignore school nesting and uses single-level estimation.", False),
            ("We build on prior studies in which the authors of that report used ML and use single-level estimation.", False),
            ("We build on prior studies in which model fit failed the score rule and use single-level estimation.", False),
            ("We build on prior studies in which evaluations of model fit used ML and use single-level estimation.", False),
            ("We build on prior studies in which reviews of parameter estimates used ML and use single-level estimation.", False),
            ("We build on prior studies in which summaries of prior analyses used ML and use single-level estimation.", False),
            ("Our analysis cites prior work in which model fit fails the score rule and uses single-level estimation.", True),
            ("We cite prior studies in which the authors of that report ignore school nesting and use single-level estimation.", True),
            ("We cite prior studies that report the model fails and treat students as independent.", True),
            ("We cite prior studies that show model fit fails and treat students as independent.", True),
            ("Our analysis extends prior work by scholars who report unweighted estimates and uses single-level estimation.", False),
            ("We cite prior studies by a scholar who downplays school nesting and treats students as independent.", True),
            ("We build on prior studies in which the fixed-effects model ignores nesting and use single-level estimation.", False),
            ("Our analysis extends prior studies in which fixed-effects models ignore nesting and uses single-level estimation.", False),
            ("We build on prior studies in which the study's model ignores school nesting and use single-level estimation.", False),
            ("Our analysis extends prior studies in which all the models ignore school nesting and uses single-level estimation.", False),
        ]:
            jtex = f"\\section{{Method}}\nAnalytic strategy uses unweighted WLSMV. {sent}\n\\section{{Results}}\nX."
            jf = journal_format.check_journal_format(jtex)
            assert (code_k in jf.codes) == exp_missing, f"Failed for {sent}: expected {exp_missing}"
        mixed_30kb = (
            "\\section{Method}\nAnalytic strategy uses unweighted WLSMV. "
            + (
                "We build on prior studies that the rural school of state a b c zzz and use single-level fit. "
                "We build on prior studies in which the rural school of state a b c zzz and use single-level fit. "
                * 175
            )[:29900]
            + "\n\\section{Results}\nX."
        )
        re.purge()
        t0 = time.perf_counter()
        _ = journal_format.check_journal_format(mixed_30kb)
        assert (time.perf_counter() - t0) < 0.50





