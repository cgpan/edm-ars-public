"""Phase 1j Batch 72 tests: Round 126 (TIMSS 2023 Grade 8 USA) root-cause repairs.

Every test uses clean synthetic fixtures (no NCES / HSLS-shaped variable names,
no machine-local paths, no tabs, pure ASCII) and verifies both generated-registry
activation and 100% hand-written byte identity when no generated registry is active.
"""
from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any, Iterator

import yaml

from src import (
    dataset_texts,
    key_validation,
    number_audit,
    numbers,
    prose_checks,
    registry_resolver,
    released_facts,
    table_checks,
    tables,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_registry_dict() -> dict[str, Any]:
    return {
        "schema": "edm-ars-dataset-registry/1",
        "name": "gen_mathconf_demo",
        "title": "Synthetic Grade 8 Mathematics Confidence Study",
        "data_file": "gen_mathconf_demo/student_data.csv",
        "unit_of_analysis": "student",
        "levels": {"student": 8000, "school": 200},
        "temporal_order": ["cross_sectional"],
        "survey_design": {
            "weights": {"total": "TOT_WGT"},
            "clustering": {"cluster": "SCH_ID"},
            "replicate_weights": {"available": False, "reason": "none in demo"},
        },
        "missingness": {"sentinel_codes_or_labels": [9, 9999]},
        "item_banks": {
            "confident_in_math": {
                "scale_name": "Students Confident in Mathematics",
                "items": [
                    "CONF_A",
                    "CONF_D",
                    "CONF_E",
                    "CONF_F",
                    "CONF_G",
                    "CONF_H",
                    "CONF_B",
                    "CONF_C",
                ],
                "item_labels": {
                    "CONF_A": "Usually do well in mathematics",
                    "CONF_D": "Mathematics is easy",
                    "CONF_E": "Good at working out problems",
                    "CONF_F": "Good at explaining",
                    "CONF_G": "Mathematics harder for me",
                    "CONF_H": "Mathematics makes confused",
                    "CONF_B": "Harder for me than for others",
                    "CONF_C": "Not one of my strengths",
                },
                "response_labels": {
                    "Agree a lot": 1,
                    "Agree a little": 2,
                    "Disagree a little": 3,
                    "Disagree a lot": 4,
                },
                "reverse_items": ["CONF_G", "CONF_H", "CONF_B", "CONF_C"],
            }
        },
        "variables": {
            "outcomes": [],
            "predictors": {
                "background": [
                    {
                        "name": "GRP_SEX",
                        "label": "Sex of Students",
                        "type": "categorical",
                        "wave": "cross_sectional",
                        "protected_attribute": True,
                        "values": {"1": "Girl", "2": "Boy"},
                    }
                ]
            },
        },
    }


@contextlib.contextmanager
def _activate(tmp_path: Path, reg_override: dict[str, Any] | None = None) -> Iterator[Path]:
    reg_dir = tmp_path / "reg_work"
    reg_dir.mkdir(parents=True, exist_ok=True)
    reg_file = reg_dir / "registry.yaml"
    reg_data = reg_override if reg_override is not None else _synthetic_registry_dict()
    reg_file.write_text(yaml.safe_dump(reg_data, sort_keys=False), encoding="utf-8")
    given = registry_resolver.read_given(str(reg_file), config={})
    run_dir = tmp_path / "run_out"
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = registry_resolver.install(run_dir, given)
    with registry_resolver.activated(run_dir, rec):
        yield run_dir


def _mixed_results(dif_method: str | None = None) -> dict[str, Any]:
    dif_grp: dict[str, Any] = {
        "n": 7179,
        "groups": {"1": 3528, "2": 3651},
        "levels_used": ["1", "2"],
        "rule": {
            "thresholds": {
                "p_overall": 0.01,
                "delta_pseudo_r2": 0.02,
                "delta_pseudo_r2_large": 0.05,
            }
        },
        "items": [
            {"item": "CONF_A", "p_overall": 0.142, "delta_pseudo_r2": 0.0004, "flagged": False},
            {"item": "CONF_D", "p_overall": 0.0003, "delta_pseudo_r2": 0.0018, "flagged": False},
            {"item": "CONF_E", "p_overall": 0.0002, "delta_pseudo_r2": 0.0024, "flagged": False},
            {"item": "CONF_F", "p_overall": 0.412, "delta_pseudo_r2": 0.0001, "flagged": False},
            {"item": "CONF_G", "p_overall": 0.215, "delta_pseudo_r2": 0.0003, "flagged": False},
            {"item": "CONF_H", "p_overall": 0.518, "delta_pseudo_r2": 0.0002, "flagged": False},
            {"item": "CONF_B", "p_overall": 0.301, "delta_pseudo_r2": 0.0003, "flagged": False},
            {"item": "CONF_C", "p_overall": 0.188, "delta_pseudo_r2": 0.0005, "flagged": False},
        ],
    }
    if dif_method is not None:
        dif_grp["method"] = dif_method
        dif_grp["min_rest_items"] = 3
        dif_grp["n_dropped_sparse_rest"] = 8
    return {
        "reverse_coding_check": {
            "reverse_items": ["CONF_G", "CONF_H", "CONF_B", "CONF_C"],
            "findings": [],
            "ok": True,
        },
        "measurement_results": {
            "P1_ctt": {
                "n_persons": 7611,
                "n_items": 8,
                "n_complete": 7179,
                "cronbach_alpha": 0.875,
                "items": [
                    {
                        "item": "CONF_A",
                        "mean": 1.92,
                        "sd": 0.92,
                        "n_used": 7560,
                        "item_total_r": 0.692,
                        "response_percentages": {"1": 0.385, "2": 0.390, "3": 0.142, "4": 0.083},
                    },
                    {
                        "item": "CONF_D",
                        "mean": 2.39,
                        "sd": 1.00,
                        "n_used": 7459,
                        "item_total_r": 0.751,
                        "response_percentages": {"1": 0.209, "2": 0.359, "3": 0.261, "4": 0.171},
                    },
                    {
                        "item": "CONF_E",
                        "mean": 2.45,
                        "sd": 0.99,
                        "n_used": 7485,
                        "item_total_r": 0.712,
                        "response_percentages": {"1": 0.185, "2": 0.361, "3": 0.273, "4": 0.180},
                    },
                    {
                        "item": "CONF_F",
                        "mean": 2.58,
                        "sd": 1.01,
                        "n_used": 7500,
                        "item_total_r": 0.500,
                        "response_percentages": {"1": 0.159, "2": 0.327, "3": 0.286, "4": 0.228},
                    },
                    {
                        "item": "CONF_G",
                        "mean": 2.36,
                        "sd": 1.10,
                        "n_used": 7501,
                        "item_total_r": 0.664,
                        "response_percentages": {"1": 0.286, "2": 0.275, "3": 0.235, "4": 0.204},
                    },
                    {
                        "item": "CONF_H",
                        "mean": 2.70,
                        "sd": 1.00,
                        "n_used": 7545,
                        "item_total_r": 0.599,
                        "response_percentages": {"1": 0.149, "2": 0.252, "3": 0.351, "4": 0.248},
                    },
                    {
                        "item": "CONF_B",
                        "mean": 2.39,
                        "sd": 1.04,
                        "n_used": 7506,
                        "item_total_r": 0.621,
                        "response_percentages": {"1": 0.237, "2": 0.316, "3": 0.267, "4": 0.181},
                    },
                    {
                        "item": "CONF_C",
                        "mean": 2.57,
                        "sd": 1.11,
                        "n_used": 7514,
                        "item_total_r": 0.681,
                        "response_percentages": {"1": 0.221, "2": 0.254, "3": 0.257, "4": 0.269},
                    },
                ],
            },
            "P2_omega": {"omega_total": 0.926},
            "P3_cfa": {
                "fit": {"cfi": 0.935, "tli": 0.909, "rmsea": 0.248, "srmr": 0.094, "pvalue": 0.0},
                "fit_rule": {
                    "cfi_pass": True,
                    "tli_pass": False,
                    "rmsea_pass": False,
                    "srmr_pass": False,
                    "overall_pass": False,
                    "thresholds": {"cfi": 0.90, "tli": 0.95, "rmsea": 0.06, "srmr": 0.08},
                },
                "loadings": [
                    {"item": "CONF_A", "est_std": 0.796, "se": 0.004},
                    {"item": "CONF_D", "est_std": 0.883, "se": 0.003},
                    {"item": "CONF_E", "est_std": 0.842, "se": 0.004},
                    {"item": "CONF_F", "est_std": 0.658, "se": 0.006},
                    {"item": "CONF_G", "est_std": 0.796, "se": 0.005},
                    {"item": "CONF_H", "est_std": 0.716, "se": 0.005},
                    {"item": "CONF_B", "est_std": 0.740, "se": 0.005},
                    {"item": "CONF_C", "est_std": 0.804, "se": 0.005},
                ],
            },
            "P4_grm": {
                "n": 7611,
                "conditional_se_min": 0.29,
                "conditional_se_max": 1.231,
                "conditional_se_at_min_theta": 1.231,
                "conditional_se_at_max_theta": 0.59,
                "params": [
                    {"item": "CONF_A", "a": 2.18, "b": [-1.2, -0.1, 0.9]},
                    {"item": "CONF_D", "a": 2.94, "b": [-0.8, 0.2, 1.1]},
                    {"item": "CONF_E", "a": 2.51, "b": [-0.7, 0.3, 1.2]},
                    {"item": "CONF_F", "a": 1.65, "b": [-0.6, 0.4, 1.3]},
                    {"item": "CONF_G", "a": 1.70, "b": [-0.9, 0.1, 1.0]},
                    {"item": "CONF_H", "a": 1.51, "b": [-0.5, 0.5, 1.4]},
                    {"item": "CONF_B", "a": 1.52, "b": [-0.7, 0.2, 1.1]},
                    {"item": "CONF_C", "a": 2.01, "b": [-0.6, 0.3, 1.0]},
                ],
            },
            "P5_dif": {"GRP_SEX": dif_grp},
            "P6_invariance": {
                "GRP_SEX": {
                    "n_analyzed": 7611,
                    "n_dropped_missing_group": 0,
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "converged": True, "fit": {"cfi": 0.934, "rmsea": 0.254}}
                    ],
                }
            },
        },
    }


def _mixed_data_report(miss_group: int = 0) -> dict[str, Any]:
    return {
        "original_n": 8074,
        "analytic_n": 7611,
        "survey_design": {"weight_in_extract": False, "weight_modeled": False, "cluster_modeled": False},
        "grouping_level_counts": {"GRP_SEX": {"1": 3750, "2": 3861 - miss_group, "_n_missing": miss_group}},
        "reverse_coding": {
            "anchors": ["CONF_A", "CONF_D", "CONF_E", "CONF_F"],
            "items": {
                "CONF_G": {"r_with_anchor": 0.408, "state": "reversed"},
                "CONF_H": {"r_with_anchor": 0.391, "state": "reversed"},
                "CONF_B": {"r_with_anchor": 0.385, "state": "reversed"},
                "CONF_C": {"r_with_anchor": 0.469, "state": "reversed"},
            },
            "state": "reversed",
        },
        "value_labels": {
            "CONF_A": {
                "role": "item",
                "registry_codebook_codes": {
                    "1": "Agree a lot",
                    "2": "Agree a little",
                    "3": "Disagree a little",
                    "4": "Disagree a lot",
                },
            }
        },
    }


def test_b72_1_key_validation_and_numbers_cohort_and_abbreviation_spans(tmp_path: Path) -> None:
    abs_timss = (
        "The data are TIMSS 2023 U.S. Grade 8 Student Data, with an analytic sample of "
        "\\val{data_report.analytic_n} students who answered at least one item."
    )
    # Without active registry, hand-written behavior is preserved unchanged.
    assert registry_resolver.active() is None
    hw_spans = key_validation._sentence_spans(abs_timss)
    assert len(hw_spans) == 2

    with _activate(tmp_path):
        gen_spans = key_validation._sentence_spans(abs_timss)
        assert len(gen_spans) == 1
        val_res = key_validation.validate_section(
            abs_timss, ["data_report.analytic_n"], abstract=True
        )
        assert val_res.bare_numerals == []
        assert numbers.abstract_bare_numeral_findings("\\abstract{" + abs_timss + "}") == []

        # Ordinal / cycle / round / cohort masks (Must-1 & N3)
        ord_abs = (
            "In Cycle 8, Round 6, and Cohort 2, we assess 8th-grade, 8th grade, "
            "8th--grade, and 8th-graders with \\val{data_report.analytic_n} cases."
        )
        assert (
            key_validation.validate_section(
                ord_abs, ["data_report.analytic_n"], abstract=True
            ).bare_numerals
            == []
        )
        assert numbers.abstract_bare_numeral_findings("\\abstract{" + ord_abs + "}") == []

        # Study numbers in abstract MUST still be caught
        study_abs = "We test 8 items across 4 categories and 2 groups reaching 0.81 with $N = 412$ and $F_{2, 1450}$."
        bare = key_validation.validate_section(study_abs, [], abstract=True).bare_numerals
        for tok in ("8", "4", "2", "0.81", "412", "1450"):
            assert any(tok in b for b in bare)

        # Must-2: sentence-final U.S. / U.K. and closing quotes split, while Dr./No./Fig. and 'piano.' behave cleanly
        two_sents = "The data are TIMSS 2023 U.S. We fit an ordinal factor model."
        assert len(key_validation._sentence_spans(two_sents)) == 2
        quoted_sents = "Students were sampled ``in the U.S.'' Next, we estimated reliability."
        assert len(key_validation._sentence_spans(quoted_sents)) == 2
        piano_sents = "Students practiced the piano. Next, they took the survey."
        assert len(key_validation._sentence_spans(piano_sents)) == 2
        abbr_single = "Dr. Smith checked No. 4 in Fig. 2 for this U.S. sample."
        assert len(key_validation._sentence_spans(abbr_single)) == 1


def test_b72_2_complete_case_dif_method_mends_and_guards(tmp_path: Path) -> None:
    res_cc = _mixed_results(dif_method=None)
    dr_cc = _mixed_data_report(miss_group=0)
    tex_cc = (
        "The differential item functioning models use an available-item\nrest score.\n\n"
        "The DIF analysis uses an available-item rest mean as its rest score. "
        "Each student's rest score is the mean of the observed items other than the item under test, "
        "which requires at least a minimum number of observed rest items; students with too few "
        "observed responses to form a stable rest score are excluded from that facet.\n\n"
        "This analysed sample is smaller than the analytic sample of "
        "\\val{results.measurement_results.P6_invariance.GRP_SEX.n_analyzed} because the analysis "
        "drops rows with a missing grouping value and rows too sparse on the remaining items to "
        "support an available-item % inline comment\nrest score.\n\n"
        "The DIF models also analysed \\val{results.measurement_results.P5_dif.GRP_SEX.n} students "
        "rather than the full analytic sample, because the available-item rest-mean approach requires "
        "a minimum number of observed rest items and excludes sparse-response rows. "
        "The DIF models analysed \\val{results.measurement_results.P5_dif.GRP_SEX.n} students "
        "rather than the full analytic sample because the available-item rest-mean approach requires "
        "a minimum number of observed rest items and excludes sparse-response rows.\n\n"
        "With no missing sex codes, the DIF analysis uses an available-item rest mean. "
        "Available-item rest-mean matching is used in the DIF models. "
        "Available-item rest scores are computed per item in the DIF models. "
        "The DIF models use available-item rest means. "
        "The DIF models use an available-item rest-mean score. "
        "The DIF models use available-item rest-mean scores. "
        "Available-item rest-mean conditioning is used in the DIF models. "
        "Each student's available-item rest score is summed on complete rows. "
        "This sample is smaller than the analytic sample because the DIF models drop rows with a missing grouping value and rows too sparse on the remaining items. "
        "Under the available-item rest-mean approach, each item is tested separately. "
        "The available-item rest scores are computed per item. "
        "Sparse-response rows are excluded from the DIF models.\n\n"
        "Unlike an available-item rest mean, complete-case matching does not use an available-item rest score. "
        "An available-item rest mean is not used in the DIF analysis. "
        "Sparse-response rows are not excluded from the DIF models. "
        "DIF uses complete-case rest-score matching across all scale items and never uses "
        "an available-item rest score, a minimum rest-item count, or sparse-response rows. "
        "Without an available-item rest score, a minimum rest-item count, or sparse-response rows, DIF uses complete cases. "
        "Unlike an available-item rest score, an available-item rest mean, or sparse-response rows, complete-case DIF requires observed responses on all scale items."
    )
    with _activate(tmp_path) as run_dir:
        pre_conf = released_facts._b72_conflicts(tex_cc, res_cc, dr_cc, str(run_dir))
        assert len([c for c in pre_conf if c[0][0] == "dif-complete-case-called-available-rest"]) >= 8
        mended, rec = prose_checks.repair_reader_prose_artifacts(
            tex_cc, str(run_dir), results=res_cc, data_report=dr_cc
        )
        assert rec["by_kind"].get("dif_complete_case_method", 0) >= 8
        assert "excludes rows with any missing item response across the scale" in mended
        assert "rather than the full analytic sample, because complete-case rest-score matching requires observed responses on all scale items and excludes incomplete item vectors." in mended
        assert "rather than the full analytic sample because complete-case rest-score matching requires observed responses on all scale items and excludes incomplete item vectors." in mended
        assert "Complete-case rest-score matching is used in the DIF models." in mended
        assert "Complete-case rest scores are computed per item in the DIF models." in mended
        assert "The DIF models use complete-case rest scores." in mended
        assert "The DIF models use a complete-case rest score." in mended
        assert "Complete-case rest-score conditioning is used in the DIF models." in mended
        assert "Each student's complete-case rest score is summed on complete rows." in mended
        assert "because the DIF models exclude rows with any missing item response across the scale." in mended
        assert "Under the complete-case rest-score approach, each item is tested separately." in mended
        assert "matching matching" not in mended
        assert "score score" not in mended
        assert "matching scores" not in mended
        assert "matchings" not in mended
        assert "The complete-case rest scores are computed per item." in mended
        assert "Incomplete-item rows are excluded from the DIF models." in mended
        assert "drops rows with a missing grouping value" not in mended
        assert "\\val{results.measurement_results.P6_invariance.GRP_SEX.n_analyzed}" in mended
        assert "\\val{results.measurement_results.P5_dif.GRP_SEX.n}" in mended
        # Contrastive, post-NP passive/subject negated, and Oxford-comma negated list sentences stay untouched
        assert "Unlike an available-item rest mean, complete-case matching does not use an available-item rest score." in mended
        assert "An available-item rest mean is not used in the DIF analysis." in mended
        assert "Sparse-response rows are not excluded from the DIF models." in mended
        assert (
            "DIF uses complete-case rest-score matching across all scale items and never uses "
            "an available-item rest score, a minimum rest-item count, or sparse-response rows."
        ) in mended
        assert (
            "Without an available-item rest score, a minimum rest-item count, or sparse-response rows, DIF uses complete cases."
            in mended
        )
        assert (
            "Unlike an available-item rest score, an available-item rest mean, or sparse-response rows, complete-case DIF requires observed responses on all scale items."
            in mended
        )
        assert released_facts._b72_conflicts(mended, res_cc, dr_cc, str(run_dir)) == []
        mended2, rec2 = prose_checks.repair_reader_prose_artifacts(
            mended, str(run_dir), results=res_cc, data_report=dr_cc
        )
        assert mended2 == mended
        assert rec2["total_rewrites"] == 0

        # When method == "available_rest_mean" (like PISA), nothing fires
        res_arm = _mixed_results(dif_method="available_rest_mean")
        assert prose_checks.b72_complete_case_dif_method_issues(tex_cc, res_arm, dr_cc) == []

        # Must-3: when n_dropped_missing_group > 0 and P6_invariance.<grp>.n_analyzed is called 'analytic sample'
        res_mg = _mixed_results(dif_method=None)
        res_mg["measurement_results"]["P6_invariance"]["GRP_SEX"]["n_dropped_missing_group"] = 12
        dr_mg = _mixed_data_report(miss_group=12)
        tex_mg = (
            "This analysed sample is smaller than the analytic sample of "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.n_analyzed} because the analysis "
            "drops rows with a missing grouping value and rows too sparse on the remaining items."
        )
        mended_mg, _ = prose_checks.repair_reader_prose_artifacts(
            tex_mg, str(run_dir), results=res_mg, data_report=dr_mg
        )
        assert "smaller than the invariance sample of" in mended_mg
        assert "excludes rows with any missing item response across the scale." in mended_mg

        # Must-3: multi-group P5_dif where GRP_CC is complete-case and GRP_ARM is available_rest_mean
        res_multi = _mixed_results(dif_method=None)
        res_multi["measurement_results"]["P5_dif"]["GRP_ARM"] = {
            "n": 7000,
            "method": "available_rest_mean",
            "items": [{"item": "CONF_A", "p_overall": 0.2, "delta_pseudo_r2": 0.001, "flagged": False}],
        }
        tex_multi = (
            "For \\val{results.measurement_results.P5_dif.GRP_ARM.n}, DIF uses an available-item rest mean. "
            "For \\val{results.measurement_results.P5_dif.GRP_SEX.n}, DIF uses an available-item rest mean."
        )
        issues_multi = prose_checks.b72_complete_case_dif_method_issues(tex_multi, res_multi, dr_cc)
        assert len(issues_multi) == 1


def test_b72_3_tables_note_polarity_mixed_subset_and_finalize_autoload(tmp_path: Path) -> None:
    res = _mixed_results(dif_method=None)
    dr = _mixed_data_report(miss_group=0)
    ents = numbers.inventory(res, dr)

    # Hand-written (no active registry): original Table 1 note preserved
    assert registry_resolver.active() is None
    hw_tab = tables._build_items(res, dr, {}, "psychometrics")
    assert hw_tab is not None
    assert "original response scale" in hw_tab["notes"][0]

    # Should-1 (diff review): when data_report lacks value_labels, fallback to active registry content() prefers matching item_banks
    reg_multi_bank = _synthetic_registry_dict()
    reg_multi_bank["item_banks"] = {
        "other_agree_upward": {
            "scale_name": "Other Scale",
            "items": ["OTH_1", "OTH_2"],
            "response_labels": {"Disagree a lot": 1, "Agree a lot": 4},
        },
        "confident_in_math": reg_multi_bank["item_banks"]["confident_in_math"],
    }
    with _activate(tmp_path / "mb", reg_override=reg_multi_bank):
        dr_no_vl = _mixed_data_report(miss_group=0)
        dr_no_vl.pop("value_labels", None)
        assert prose_checks._b72_is_disagree_upward_reversed_scale(res, dr_no_vl)

    with _activate(tmp_path) as run_dir:
        # Write results.json, data_report.json, and numbers.tex to disk to test finalize data_report=None autoload (Must-5)
        (run_dir / "results.json").write_text(json.dumps(res), encoding="utf-8")
        (run_dir / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
        (run_dir / "numbers.tex").write_text(numbers.render_macros(ents), encoding="utf-8")

        gen_tab = tables._build_items(res, dr, {}, "psychometrics")
        assert gen_tab is not None
        assert "original response scale" not in gen_tab["notes"][0]
        assert "reverse-coded prior to analysis" in gen_tab["notes"][0]
        assert "aligned response scale" in gen_tab["notes"][0]
        # Verify zero table_checks / number_audit violations on the new Table 1 note (Should-1)
        note_str = gen_tab["notes"][0]
        assert re.search(r"\d", note_str) is None
        assert "_" not in note_str
        assert table_checks._DIFFERENCE_CLAIM_RE.search(note_str) is None
        assert table_checks._RELIABILITY_CLAIM_RE.search(note_str) is None
        assert table_checks._CI_CLAIM_RE.search(note_str) is None

        # Unidirectional scale (no reverse coding): original Table 1 note preserved even under active registry
        res_unrev = _mixed_results(dif_method="available_rest_mean")
        res_unrev["reverse_coding_check"] = None
        dr_unrev = _mixed_data_report(miss_group=0)
        dr_unrev["reverse_coding"] = {}
        unrev_tab = tables._build_items(res_unrev, dr_unrev, {}, "psychometrics")
        assert unrev_tab is not None
        assert "original response scale" in unrev_tab["notes"][0]

        # Full-reversal guard (Must-5): if all 8 items were reversed, Disagree-upward inversion must NOT fire
        dr_all_rev = _mixed_data_report(miss_group=0)
        dr_all_rev["reverse_coding"] = {
            "anchors": [],
            "state": "reversed",
            "items": {f"CONF_{c}": {"state": "reversed"} for c in ("A", "D", "E", "F", "G", "H", "B", "C")},
        }
        assert not prose_checks._b72_is_disagree_upward_reversed_scale(res_unrev, dr_all_rev)

        # Diff review Must-1..3 & Should-1 checks: pre-reversal raw polarity, apostrophe/dot fronted PP, punc-free 'from', & single-stat scoping
        pre_rev_pol = (
            "Before reverse-coding, higher codes on the negatively worded items indicate greater confidence, "
            "so reversing those four items aligns lower codes with greater confidence. "
            "On the raw negatively worded items, higher codes point toward greater confidence. "
            "On the aligned scale, higher codes point toward greater disagreement. "
            "On the test information curve, higher values indicate greater precision. "
            "For CFI and TLI, higher values indicate greater fit. "
            "For RMSEA and SRMR, higher values indicate greater approximation error. "
            "For McFadden delta pseudo-R2, higher values indicate stronger differential item functioning. "
            "Higher values represent stronger internal consistency."
        )
        assert prose_checks.b72_reverse_coded_code_direction_issues(pre_rev_pol, res, dr) == []
        extra_pol, _ = prose_checks.repair_reader_prose_artifacts(
            "When negatively worded items are reverse-coded, higher codes point toward greater confidence. "
            "The four negatively worded items were reverse-coded, with higher response codes indicating greater confidence.",
            str(run_dir),
            results=res,
            data_report=dr,
        )
        assert "lower codes point toward greater confidence." in extra_pol
        assert "with lower response codes indicating greater confidence." in extra_pol
        for neg_cav in (
            "Scores cannot be compared across student sex without an item-bias caveat.",
            "Comparing scores across student sex without an item-bias caveat is not warranted.",
            "Without an item-bias caveat, scores cannot be compared across student sex.",
            "Without an item-bias caveat, girls' and boys' scores cannot be compared across student sex.",
            "Without an item-bias caveat, TIMSS 2023 U.S. mathematics-confidence scores cannot be compared across student sex.",
        ):
            assert prose_checks.b72_unqualified_item_bias_caveat_issues(neg_cav, res, dr) == []

        r3_m1, _ = prose_checks.repair_reader_prose_artifacts(
            "The four reverse-keyed items carry the lowest discriminations from 1.51 to 2.01. "
            "The four reverse-keyed items carry the lowest loading. "
            "In calibration, the same split appears in the graded response model, where the reverse-keyed items carry the lowest discriminations, from 1.51 to 2.01.",
            str(run_dir),
            results=res,
            data_report=dr,
        )
        assert "discriminationsfrom" not in r3_m1
        assert "The four reverse-keyed items span discriminations from 1.51 to 2.01." in r3_m1
        assert "The four reverse-keyed items have loadings overlapping the positive anchors." in r3_m1
        assert "In calibration, a mixed pattern appears in the graded response model," in r3_m1

        # Single-statistic below_anc_re scoping (Should-1): when GRM discriminations genuinely sit below anchors while loadings overlap
        res_grm_low = _mixed_results(dif_method=None)
        for idx_i, row_i in enumerate(res_grm_low["measurement_results"]["P4_grm"]["params"]):
            row_i["a"] = 2.40 - 0.05 * idx_i if idx_i < 4 else 1.20 - 0.05 * idx_i
        assert (
            prose_checks.b72_mixed_keyed_subset_issues(
                "In the GRM, the reverse-keyed items sit below the positive anchors in discrimination.",
                res_grm_low,
                dr,
            )
            == []
        )
        assert (
            len(
                prose_checks.b72_mixed_keyed_subset_issues(
                    "In the CFA, the reverse-keyed items sit below the positive anchors in loading.",
                    res_grm_low,
                    dr,
                )
            )
            == 1
        )
        cap_cav, _ = prose_checks.repair_reader_prose_artifacts(
            "Without an item-bias caveat, scores can be compared across student sex.",
            str(run_dir),
            results=res,
            data_report=dr,
        )
        assert cap_cav.startswith("Without an item-level DIF caveat")

        res_disj = _mixed_results(dif_method=None)
        for idx_i, row_i in enumerate(res_disj["measurement_results"]["P1_ctt"]["items"]):
            row_i["item_total_r"] = 0.80 - 0.01 * idx_i if idx_i < 4 else 0.40 - 0.01 * idx_i
        for idx_i, row_i in enumerate(res_disj["measurement_results"]["P3_cfa"]["loadings"]):
            row_i["est_std"] = 0.85 - 0.01 * idx_i if idx_i < 4 else 0.50 - 0.01 * idx_i
        for idx_i, row_i in enumerate(res_disj["measurement_results"]["P4_grm"]["params"]):
            # Swap anchors 0 and 1 so ranks_agree is False while subsets remain strictly disjoint
            row_i["a"] = (2.40 if idx_i == 1 else (2.30 if idx_i == 0 else 2.20 - 0.05 * idx_i)) if idx_i < 4 else 1.20 - 0.05 * idx_i
        disj_out, _ = prose_checks.repair_reader_prose_artifacts(
            "Three independent summaries of the same eight items converge on the same ordering.",
            str(run_dir),
            results=res_disj,
            data_report=dr,
        )
        assert "differ in exact item rank ordering across the three summaries." in disj_out

        # Full r126 prose block covering #0-#6, B[2], B[3], \subsection{...} braces, and Table 1 note
        raw_tex = (
            "\\section{Introduction}\n"
            "It documents a DIF assessment applied to all eight items and isolating the four reverse-keyed items.\n\n"
            "RQ2 (reliability). Do Cronbach's alpha and omega-total agree about the precision of the reverse-keyed items?\n\n"
            "The negatively worded items were reverse-keyed once so that higher codes on all eight items point toward greater confidence. "
            "On raw unreversed negative items, higher codes point toward greater disagreement.\n\n"
            "\\subsection{Reliability Is High, but Alpha and Omega Tell Different Stories About the Reverse-Keyed Items}\n\n"
            "The four reverse-keyed items carry the lowest discriminations: "
            "\\val{results.measurement_results.P4_grm.params.5.a} and \\val{results.measurement_results.P4_grm.params.7.a}. "
            "The conditional standard error reaches its maximum of \\val{results.measurement_results.P4_grm.conditional_se_max} "
            "at the lower end of the grid, \\val{results.measurement_results.P4_grm.conditional_se_at_min_theta}; at the upper end "
            "it is \\val{results.measurement_results.P4_grm.conditional_se_at_max_theta}.\n\n"
            "``Good at explaining'' carries the lowest loading, and the four reverse-keyed items sit below the positively worded anchors on both statistics.\n\n"
            "\\begin{table}[t]\n\\begin{tablenotes}\\footnotesize\n"
            "\\item \\textit{Note.} " + prose_checks._B72_ORIG_TAB1_NOTE + "\n"
            "\\end{tablenotes}\n\\end{table}\n\n"
            "The same split appears in the graded response model, where the reverse-keyed items carry the lowest discriminations, "
            "from \\val{results.measurement_results.P4_grm.params.5.a} to \\val{results.measurement_results.P4_grm.params.7.a}. "
            "Three independent summaries of the same eight items converge on the same ordering. "
            "That convergence is suggestive.\n\n"
            "Scores can be compared across student sex without an item-bias caveat. "
            "The four negatively worded items in this scale behave differently from the anchors on every summary this study computed, "
            "and that difference is informative."
        )
        orig_vals = key_validation.val_keys(raw_tex)
        ntex_str = (run_dir / "numbers.tex").read_text(encoding="utf-8")
        top_findings_pre = released_facts.claim_number_conflict_findings(
            raw_tex, ntex_str, [], res, data_report=dr, output_dir=str(run_dir)
        )
        assert any("Disagree-upward" in str(f.get("message")) for f in top_findings_pre)
        assert any("mixed-keyed item subset" in str(f.get("message")) for f in top_findings_pre)
        pre_c = released_facts._b72_conflicts(raw_tex, None, None, str(run_dir))
        assert {c[0][0] for c in pre_c} == {
            "reverse-coded-code-direction-inverted",
            "mixed-keyed-subset-ordering-conflict",
            "unqualified-item-bias-caveat",
        }

        # Call repair_reader_prose_artifacts with data_report=None just as finalize.py:8293 does!
        repaired, rec = prose_checks.repair_reader_prose_artifacts(
            raw_tex, str(run_dir), results=res, data_report=None
        )
        assert rec["by_kind"]["reversed_items_table_note"] == 1
        assert rec["by_kind"]["reverse_coded_code_direction"] == 1
        assert rec["by_kind"]["mixed_keyed_subset"] >= 7
        assert rec["by_kind"]["unqualified_item_bias_caveat"] == 1
        assert rec["by_kind"]["duplicate_endpoint_se"] == 1

        # Brace balance, \val preservation, negative-target preservation, & 0 remaining conflicts
        assert repaired.count("{") == repaired.count("}")
        assert "\\subsection{Reliability Is High, but Alpha and Omega Tell Different Stories Under Unequal Item Loadings}" in repaired
        assert "so that lower codes on all eight items point toward greater confidence." in repaired
        assert "higher codes point toward greater disagreement." in repaired
        assert "overlap the positively worded anchors on both statistics." in repaired
        assert "show overlapping positive-anchor and reverse-keyed item ranges. That pattern is suggestive." in repaired
        assert "without an item-level DIF caveat within this unweighted, single-level analytic sample (conditional on the misspecified single-factor baseline)." in repaired
        assert "(matching the lower-endpoint value of \\val{results.measurement_results.P4_grm.conditional_se_at_min_theta})" in repaired
        assert key_validation.val_keys(repaired) == orig_vals
        assert ", not " not in repaired and "rather than" not in repaired
        assert released_facts._b72_conflicts(repaired, None, None, str(run_dir)) == []

        # 2-pass idempotency & Could-1 empty-values fallback
        repaired2, rec2 = prose_checks.repair_reader_prose_artifacts(
            repaired, str(run_dir), results=res, data_report=None
        )
        assert repaired2 == repaired
        assert rec2["total_rewrites"] == 0
        assert (
            len(
                prose_checks.b72_duplicate_endpoint_se_appositive_issues(
                    raw_tex, results=res, values={}
                )
            )
            == 1
        )


def test_b72_commit3_dataset_texts_substitutions_and_hygiene(tmp_path: Path) -> None:
    entries = dataset_texts.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]
    assert len(entries) == 4
    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["skill:psychometrics-measurement-protocol"]) == 8
    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["skill:r-bridge-execution"]) == 3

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
    # Preserve B71 pinned substrings verbatim (Must-4)
    assert (
        "available_rest_mean requires min_rest_items observed rest items and reconcile "
        "P5_dif.<group>.n with both n_dropped_missing_group and n_dropped_sparse_rest"
    ) in joined_norm
    assert "P5_dif.<group>.method == \"available_rest_mean\"" in joined_norm
    assert "mixed-keyed scales" in joined_norm
    assert "lower numeric codes" in joined_norm

    raw_psy = (
        (ROOT / "skills" / "methodology" / "psychometrics-measurement-protocol" / "SKILL.md")
        .read_text(encoding="utf-8")
        .split("---", 2)[2]
        .lstrip("\n")
    )
    with _activate(tmp_path):
        sub_psy = dataset_texts.substitute(
            "skill:psychometrics-measurement-protocol", raw_psy, "gen_mathconf_demo"
        )
    assert 'available-item rest-mean (`method="available_rest_mean"`)' in sub_psy
