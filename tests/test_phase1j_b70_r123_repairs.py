"""Phase 1j Batch 70: Round 123 root-cause repairs (B70-1..B70-4 + Commit 3).

Synthetic fixtures only (gen_...), zero hand-written survey variable names, zero
local paths, zero non-ASCII bytes, zero tabs. Every test cleans up active registries.
"""
from __future__ import annotations

import copy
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
    finalize,
    numbers,
    prose_checks,
    prose_style,
    registry_resolver,
    released_facts,
    writer_contract,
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
                    "IT_QA": "I often worry that it will be difficult in math classes",
                    "IT_QB": "I get very tense when doing math homework",
                    "IT_QC": "I get very nervous doing math problems",
                    "IT_QD": "I feel helpless when doing a math problem",
                    "IT_QE": "I worry that I will get poor marks in math",
                    "IT_QF": "I feel anxious about failing in math",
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
    with registry_resolver.activated(folder, rec):
        yield folder


def _demo_results() -> dict[str, Any]:
    theta_grid = [-3.0 + 0.25 * i for i in range(25)]
    ti = [0.134574, 0.20] + [14.5] * 5 + [13.63537871] + [15.0] * 6 + [13.6809975] + [18.0] * 8 + [0.40, 0.130271]
    assert len(ti) == 25
    return {
        "scale_name": "Mathematics Anxiety",
        "figures_metadata": [
            {
                "id": "psy_fig1_information",
                "data_fit": {"n_clipped": 0, "axes": {"pa": {"y": [0.0, 2.89696]}}},
                "collision_audit": {"n_axes": 2, "n_texts": 8},
                "encodings_v2": {"data_fit": {"n_clipped": 0}, "interval_marks": {"count": 0}},
                "tick_labels": {"x": ["-3", "0", "3"]},
                "binning": {"n_bins": 10},
            }
        ],
        "measurement_results": {
            "invariance_rule": {
                "thresholds": {"delta_cfi": -0.01, "delta_rmsea": 0.015, "configural_cfi": 0.90}
            },
            "P1_ctt": {
                "n_complete": 0,
                "matrix_fill_rate": 83.0,
                "items": [
                    {
                        "item": "IT_QA",
                        "item_label": "I often worry that it will be difficult in math classes",
                        "mean": 2.35,
                        "sd": 0.94,
                        "item_total_r": 0.74,
                        "response_distribution": {"1": 20.72, "2": 36.30, "3": 30.68, "4": 12.30},
                    },
                    {
                        "item": "IT_QB",
                        "item_label": "I get very tense when doing math homework",
                        "mean": 2.59,
                        "sd": 0.91,
                        "item_total_r": 0.76,
                        "response_distribution": {"1": 13.80, "2": 28.60, "3": 42.20, "4": 15.40},
                    },
                    {
                        "item": "IT_QC",
                        "item_label": "I get very nervous doing math problems",
                        "mean": 2.66,
                        "sd": 0.89,
                        "item_total_r": 0.80,
                        "response_distribution": {"1": 11.70, "2": 26.90, "3": 44.80, "4": 16.60},
                    },
                    {
                        "item": "IT_QD",
                        "item_label": "I feel helpless when doing a math problem",
                        "mean": 2.76,
                        "sd": 0.88,
                        "item_total_r": 0.72,
                        "response_distribution": {"1": 10.68, "2": 22.00, "3": 47.95, "4": 19.37},
                    },
                    {
                        "item": "IT_QE",
                        "item_label": "I worry that I will get poor marks in math",
                        "mean": 2.30,
                        "sd": 0.97,
                        "item_total_r": 0.78,
                        "response_distribution": {"1": 23.52, "2": 35.60, "3": 27.80, "4": 13.08},
                    },
                    {
                        "item": "IT_QF",
                        "item_label": "I feel anxious about failing in math",
                        "mean": 2.33,
                        "sd": 1.01,
                        "item_total_r": 0.77,
                        "response_distribution": {"1": 24.87, "2": 32.40, "3": 27.50, "4": 15.23},
                    },
                ],
                "category_extremes": {
                    "1": {
                        "max_item": "IT_QF",
                        "max_pct": 24.87,
                        "second_item": "IT_QE",
                        "second_pct": 23.52,
                        "min_item": "IT_QD",
                        "min_pct": 10.68,
                    },
                    "3": {
                        "max_item": "IT_QD",
                        "max_pct": 47.95,
                        "second_item": "IT_QC",
                        "second_pct": 44.80,
                        "min_item": "IT_QF",
                        "min_pct": 27.50,
                    },
                },
            },
            "P3_cfa": {
                "estimator": "WLSMV",
                "fit": {"cfi": 0.994, "tli": 0.990, "rmsea": 0.146, "srmr": 0.025},
                "fit_robust": {"cfi.robust": 0.892, "tli.robust": 0.820, "rmsea.robust": 0.165},
                "fit_rule": {"overall_pass": False, "rmsea_pass": False, "thresholds": {"rmsea": 0.06}},
                "loadings": [
                    {"item": "IT_QA", "est_std": 0.855, "se": 0.008},
                    {"item": "IT_QB", "est_std": 0.872, "se": 0.007},
                    {"item": "IT_QC", "est_std": 0.891, "se": 0.006},
                    {"item": "IT_QD", "est_std": 0.8442, "se": 0.009},
                    {"item": "IT_QE", "est_std": 0.9031, "se": 0.006},
                    {"item": "IT_QF", "est_std": 0.880, "se": 0.007},
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "estimator": "MLR",
                "fit": {"cfi": 0.971, "tli": 0.952, "rmsea": 0.132, "srmr": 0.031},
                "loadings": [
                    {"item": "IT_QA", "est_std": 0.805, "se": 0.010},
                    {"item": "IT_QB", "est_std": 0.820, "se": 0.009},
                    {"item": "IT_QC", "est_std": 0.8384, "se": 0.008},
                    {"item": "IT_QD", "est_std": 0.7950, "se": 0.011},
                    {"item": "IT_QE", "est_std": 0.8155, "se": 0.009},
                    {"item": "IT_QF", "est_std": 0.810, "se": 0.010},
                ],
            },
            "P4_grm": {
                "n": 4190,
                "converged": True,
                "n_grid_points": 25,
                "theta_grid": theta_grid,
                "test_information": ti,
                "central_band_1p25sd_min_info": 13.63537871,
                "central_band_1sd_min_info": 13.6809975,
                "conditional_se_min": 0.235702,
                "conditional_se_max": 2.770615,
                "conditional_se_at_min_theta": 2.726152,
                "conditional_se_at_max_theta": 2.770615,
                "marginal_reliability": 0.913,
                "params": [
                    {"item": "IT_QA", "a": 2.85, "b": [-1.20, -0.10, 1.30]},
                    {"item": "IT_QB", "a": 3.05, "b": [-1.10, 0.05, 1.15]},
                    {"item": "IT_QC", "a": 3.42, "b": [-0.95, 0.12, 1.22]},
                    {"item": "IT_QD", "a": 2.61, "b": [-1.38, -0.45, 0.94]},
                    {"item": "IT_QE", "a": 3.25, "b": [-1.05, 0.20, 1.18]},
                    {"item": "IT_QF", "a": 3.12, "b": [-0.73, 0.15, 1.12]},
                ],
            },
            "P5_dif": {
                "GRP_SEX": {
                    "method": "available_rest_mean",
                    "n": 4177,
                    "min_rest_items": 3,
                    "min_observed_items": 4,
                    "n_dropped_missing_group": 5,
                    "n_dropped_sparse_rest": 8,
                    "groups": {"1": 2088, "2": 2089},
                    "rule": {"thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}},
                    "items": [
                        {"item": "IT_QA", "delta_pseudo_r2": 4.165e-05, "p_overall": 0.828, "flagged": False},
                        {"item": "IT_QB", "delta_pseudo_r2": 0.00071, "p_overall": 0.049, "flagged": False},
                        {"item": "IT_QC", "delta_pseudo_r2": 0.00152, "p_overall": 0.001, "flagged": False},
                        {"item": "IT_QD", "delta_pseudo_r2": 0.00032947, "p_overall": 0.239, "flagged": False},
                        {"item": "IT_QE", "delta_pseudo_r2": 0.00141, "p_overall": 0.001, "flagged": False},
                        {"item": "IT_QF", "delta_pseudo_r2": 0.00361788, "p_overall": 0.0002, "flagged": False},
                    ],
                }
            },
            "P6_invariance": {
                "GRP_SEX": {
                    "n_analyzed": 4185,
                    "n_dropped_missing_group": 5,
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "holds": True, "fit": {"cfi": 0.994, "tli": 0.994, "rmsea": 0.149, "srmr": 0.025, "df": 18}},
                        {"step": "metric", "holds": True, "delta_cfi": -0.00015704, "delta_rmsea": -0.01537, "fit": {"cfi": 0.994, "tli": 0.994, "rmsea": 0.134, "srmr": 0.026}},
                        {"step": "scalar", "holds": True, "delta_cfi": 1.256e-05, "delta_rmsea": -0.02385, "delta_srmr": -0.00012, "fit": {"cfi": 0.994, "tli": 0.995, "rmsea": 0.110, "srmr": 0.027}},
                    ],
                }
            },
            "P6_invariance_numeric_sensitivity": {
                "GRP_SEX": {
                    "estimator": "ML",
                    "n_analyzed": 4185,
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "holds": True, "fit": {"cfi": 0.972, "tli": 0.953, "rmsea": 0.133, "srmr": 0.031}},
                        {"step": "metric", "holds": True, "delta_cfi": -0.00125, "delta_rmsea": -0.00148, "fit": {"cfi": 0.971, "tli": 0.955, "rmsea": 0.131, "srmr": 0.034}},
                        {"step": "scalar", "holds": True, "delta_cfi": -0.00312, "delta_rmsea": -0.00031, "fit": {"cfi": 0.968, "tli": 0.958, "rmsea": 0.131, "srmr": 0.036}},
                    ],
                }
            },
        },
    }


def _render_ntex_and_vals(res: dict[str, Any], dr: dict[str, Any] | None = None) -> tuple[str, dict[str, str]]:
    ents = numbers.inventory(res, dr or {"analytic_n": 4190, "original_n": 4552})
    ntex = numbers.render_macros(ents)
    vals = {m.group("key"): m.group("value") for m in prose_checks._NUMBER_MACRO_RE.finditer(ntex)}
    return ntex, vals


def test_b70_1a_finalize_and_writer_contract_filter_fig_audit_only_when_active(tmp_path: Path) -> None:
    causal_res = {
        "analytic_n": 1200,
        "engine": {"status": "ok", "population": {"n": 1200, "n_input": 1214, "n_dropped": 14}},
        "positivity_diagnostics": {"n_trimmed": 14},
        "figures_metadata": [
            {
                "id": "fig_one",
                "data_fit": {"n_clipped": 0},
                "collision_audit": {"n_axes": 1},
                "encodings_v2": {"interval_marks": {"count": 2}},
            }
        ],
    }
    dr = {"analytic_n": 1200, "positivity_guard": {"n_dropped": 14}}
    stub_tbl = {"contract": {"stub": True}}

    assert registry_resolver.active() is None
    ev_hw = finalize._build_consistency_evidence(None, {}, str(tmp_path), causal_res, dr, stub_tbl)
    keys_hw = {row["key"] for row in ev_hw["canonical_numbers"]}
    assert any("positivity" in k for k in keys_hw)
    assert any("figures_metadata.0." in k for k in keys_hw)

    raw_ents_hw = numbers.inventory(causal_res, dr)
    blk_none_hw = writer_contract._numbers_block(None, causal_res, dr)
    blk_list_hw = writer_contract._numbers_block(raw_ents_hw, causal_res, dr)
    assert "positivity_diagnostics.n_trimmed" in blk_none_hw
    assert "figures_metadata.0.collision_audit.n_axes" in blk_none_hw
    assert blk_list_hw == blk_none_hw

    with _activate(tmp_path) as out_dir:
        ev_gen = finalize._build_consistency_evidence(None, {}, str(out_dir), causal_res, dr, stub_tbl)
        keys_gen = {row["key"] for row in ev_gen["canonical_numbers"]}
        assert not any("figures_metadata.0." in k for k in keys_gen)

        raw_ents_gen = numbers.inventory(causal_res, dr)
        blk_none_gen = writer_contract._numbers_block(None, causal_res, dr)
        blk_list_gen = writer_contract._numbers_block(raw_ents_gen, causal_res, dr)
        assert "figures_metadata.0." not in blk_none_gen
        assert "figures_metadata.0." not in blk_list_gen


def test_b70_1b_locked_pipeline_vocabulary_rewrites_only_when_active(tmp_path: Path) -> None:
    prose_pipeline = (
        "The locked measurement model is a single unidimensional factor. "
        "The locked single-factor model does not separate those facets. "
        "The factor structure is retained as locked, and the decision thresholds are pre-specified and locked. "
        "The scoring rule remains locked in advance."
    )
    prose = prose_pipeline + " Students locked out of advanced tracks or locked into early tracks are not studied here."
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_pipeline_vocabulary(prose)
    assert "The locked measurement model" in hw_out
    assert "The locked single-factor model" in hw_out

    with _activate(tmp_path):
        gen_pipe, _ = prose_checks.repair_pipeline_vocabulary(prose_pipeline)
        surv = prose_checks.pipeline_vocabulary_survivors(gen_pipe, [gen_pipe])
        assert "locked" not in surv

        gen_out, rec = prose_checks.repair_pipeline_vocabulary(prose)
        assert rec["replaced"] >= 5
        assert "The pre-specified measurement model is a single unidimensional factor." in gen_out
        assert "The pre-specified single-factor model does not separate those facets." in gen_out
        assert "retained as pre-specified" in gen_out
        assert "pre-specified." in gen_out
        assert "remains pre-specified in advance." in gen_out
        assert "locked out of advanced tracks" in gen_out
        assert "locked into early tracks" in gen_out


def test_b70_2a_ctt_singular_superlative_multi_cat_and_step10_paraphrase(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "\\section{Results}\n"
        "Item missingness runs from \\val{results.measurement_results.P1_ctt.items.3.mean} for the helplessness item "
        "to \\val{results.measurement_results.P1_ctt.items.0.mean} for the worry-about-difficulty item. "
        "For the worry-about-poor-marks item, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} "
        "of respondents chose Strongly agree, the largest such share among the six items, and for the anxious-about-failing "
        "item the corresponding share is \\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
        "The helplessness item carries the smallest Strongly agree share at "
        "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} and the largest Disagree share at "
        "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3}.\n\n"
        "The worry-about-poor-marks item draws the largest Strongly agree share at "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}. "
        "The worry-about-poor-marks item draws the largest share of Strongly agree responses at "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}. "
        "The largest Strongly agree share is \\val{results.measurement_results.P1_ctt.category_extremes.1.second_pct}. "
        "The helplessness item carries the smallest Strongly agree share at "
        "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} and the largest Disagree share at "
        "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.3}. "
        "The two items draw the largest share of Strongly agree responses, at "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
        "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
        "Both items show the largest share of Strongly agree responses, at "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}, and "
        "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.\n"
    )
    assert registry_resolver.active() is None
    assert released_facts._b69_conflicts(tex, res, {}) == []

    with _activate(tmp_path) as out_dir:
        ntex, _vals = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        kinds = [k[0] for k, _m, _o in pre_c]
        assert kinds.count("ctt-singular-superlative-rank") == 5

        repaired, rep = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rep["by_kind"].get("ctt_singular_superlative", 0) >= 5
        assert "the second-largest such share among the six items" in repaired
        assert (
            "The helplessness item carries the smallest Strongly agree share at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} and the largest Disagree share at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3}."
        ) in repaired
        assert (
            "The anxious-about-failing item draws the largest Strongly agree share at "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        ) in repaired
        assert (
            "The anxious-about-failing item draws the largest share of Strongly agree responses at "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        ) in repaired
        assert (
            "The two items draw the largest share of Strongly agree responses, at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        ) in repaired
        assert (
            "Both items show the largest share of Strongly agree responses, at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}, and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        ) in repaired
        assert "second-largest Disagree share at \\val{results.measurement_results.P1_ctt.items.2.response_distribution.3}" in repaired
        assert released_facts._b70_conflicts(repaired, res, {}, str(out_dir), ntex) == []
        repaired2, _ = prose_checks.repair_reader_prose_artifacts(repaired, results=res, output_dir=str(out_dir))
        assert repaired2 == repaired


def test_b70_2b_cross_sentence_and_same_sentence_strongest_descriptors(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "\\section{Results}\n"
        "The strongest endorsement of anxiety appears on the two worry items. "
        "For the worry-about-poor-marks item, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} "
        "chose Strongly agree, and for the anxious-about-failing item the share is "
        "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.\n\n"
        "The two worry items show the strongest Strongly agree shares at "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
        "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.\n\n"
        "The two worry items show Strongest endorsement when comparing "
        "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1} and "
        "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}.\n"
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert sum(1 for k, _m, _o in pre_c if k[0] == "ctt-stem-descriptor") == 2

        repaired, rep = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rep["by_kind"].get("ctt_stem_descriptor", 0) == 2
        assert "The strongest endorsement of anxiety appears on two of the items." in repaired
        assert "Two of the items show the strongest Strongly agree shares" in repaired
        assert "The two worry items show Strongest endorsement when comparing" in repaired
        assert released_facts._b70_conflicts(repaired, res, {}, str(out_dir), ntex) == []
        repaired2, _ = prose_checks.repair_reader_prose_artifacts(repaired, results=res, output_dir=str(out_dir))
        assert repaired2 == repaired


def test_b70_3a_cfa_numeric_extreme_rank_all_four_cases(tmp_path: Path) -> None:
    base_res = _demo_results()
    sent = (
        "The numeric-scored sensitivity model converged as well. "
        "The numeric model preserves the rank order of the two extreme items but not the full ordering of the middle four. "
        "The MLR sensitivity model retains the full rank ordering of all six items."
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(sent, results=base_res)
    assert hw_out == sent

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(base_res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        # Case (False, True): min preserved (IT_QD=3), max shifted (IT_QE=4 -> IT_QC=2)
        pre_ft = released_facts._b70_conflicts(sent, base_res, {}, str(out_dir), ntex)
        assert len([c for c in pre_ft if c[0][0] == "cfa-numeric-extreme-rank"]) == 2
        rep_ft, _ = prose_checks.repair_reader_prose_artifacts(sent, results=base_res, output_dir=str(out_dir))
        assert "retains the same lowest-loading item while shifting the highest-loading item." in rep_ft
        assert "but not the full ordering" not in rep_ft
        assert released_facts._b70_conflicts(rep_ft, base_res, {}, str(out_dir), ntex) == []
        assert sum(prose_style.contrast_family_member_counts(rep_ft).values()) == 0

        # Case (True, False): max preserved (IT_QE=4), min shifted (IT_QD=3 -> IT_QA=0)
        res_tf = copy.deepcopy(base_res)
        res_tf["measurement_results"]["P3_cfa_numeric_sensitivity"]["loadings"][4]["est_std"] = 0.860
        res_tf["measurement_results"]["P3_cfa_numeric_sensitivity"]["loadings"][0]["est_std"] = 0.710
        rep_tf, _ = prose_checks.repair_reader_prose_artifacts(sent, results=res_tf, output_dir=str(out_dir))
        assert "retains the same highest-loading item while shifting the lowest-loading item." in rep_tf
        assert released_facts._b70_conflicts(rep_tf, res_tf, {}, str(out_dir), ntex) == []

        # Case (False, False): neither extreme preserved
        res_ff = copy.deepcopy(base_res)
        res_ff["measurement_results"]["P3_cfa_numeric_sensitivity"]["loadings"][0]["est_std"] = 0.710
        rep_ff, _ = prose_checks.repair_reader_prose_artifacts(sent, results=res_ff, output_dir=str(out_dir))
        assert "shifts both the highest-loading and lowest-loading items." in rep_ff
        assert released_facts._b70_conflicts(rep_ff, res_ff, {}, str(out_dir), ntex) == []

        # Case (True, True) with identical full rank order -> 0 conflicts, untouched
        res_tt = copy.deepcopy(base_res)
        for i, row in enumerate(base_res["measurement_results"]["P3_cfa"]["loadings"]):
            res_tt["measurement_results"]["P3_cfa_numeric_sensitivity"]["loadings"][i]["est_std"] = round(
                row["est_std"] - 0.05, 4
            )
        assert released_facts._b70_conflicts(sent, res_tt, {}, str(out_dir), ntex) == []
        rep_tt, _ = prose_checks.repair_reader_prose_artifacts(sent, results=res_tt, output_dir=str(out_dir))
        assert rep_tt == sent


def test_b70_3b_grm_central_band_min_info_strict_above_and_modals(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "It stays above \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info} across the central band "
        "spanning one and a quarter standard deviations, and above "
        "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info} across the narrower band. "
        "Test information exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} in the core and "
        "will exceed \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info} across the central band. "
        "In Discussion, it stays at or above \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}."
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert len([c for c in pre_c if c[0][0] == "grm-band-min-strict-above"]) == 4

        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rec["by_kind"].get("grm_band_min_strict_above", 0) == 4
        assert "It stays at or above \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}" in rep
        assert ", and at or above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}" in rep
        assert "Test information is at least \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}" in rep
        assert "will be at least \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}" in rep
        assert released_facts._b70_conflicts(rep, res, {}, str(out_dir), ntex) == []
        rep2, _ = prose_checks.repair_reader_prose_artifacts(rep, results=res, output_dir=str(out_dir))
        assert rep2 == rep


def test_b70_3c_grm_conditional_se_continuum_end_and_exemptions(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "It reaches its minimum of \\val{results.measurement_results.P4_grm.conditional_se_min} near the middle and "
        "its maximum of \\val{results.measurement_results.P4_grm.conditional_se_max} at the upper end of the grid, "
        "with a value of \\val{results.measurement_results.P4_grm.conditional_se_at_min_theta} at the lower end. "
        "In Discussion, the conditional standard error reaches \\val{results.measurement_results.P4_grm.conditional_se_min} "
        "and rises to \\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum. "
        "Precision weakens as the conditional standard error reaches \\val{results.measurement_results.P4_grm.conditional_se_max} "
        "at the low end of the anxiety continuum, and teams should expect poor separation at the low end."
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert len([c for c in pre_c if c[0][0] == "grm-se-continuum-end-inverted"]) == 1

        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rec["by_kind"].get("grm_se_continuum_end", 0) == 1
        assert "rises to \\val{results.measurement_results.P4_grm.conditional_se_max} at the upper end of the trait continuum." in rep
        assert "at the low end of the anxiety continuum" in rep
        assert "poor separation at the low end." in rep
        assert released_facts._b70_conflicts(rep, res, {}, str(out_dir), ntex) == []

        # Symmetric case: conditional_se_max at min_theta (-3.0)
        res_lo = copy.deepcopy(res)
        grm_lo = res_lo["measurement_results"]["P4_grm"]
        grm_lo["test_information"][0] = 0.11
        grm_lo["test_information"][-1] = 0.25
        grm_lo["conditional_se_max"] = 3.015113
        grm_lo["conditional_se_at_min_theta"] = 3.015113
        grm_lo["conditional_se_at_max_theta"] = 2.0
        tex_lo = "The conditional SE rises to \\val{results.measurement_results.P4_grm.conditional_se_max} at the upper end of the trait continuum."
        ntex_lo, _ = _render_ntex_and_vals(res_lo)
        (out_dir / "numbers.tex").write_text(ntex_lo, encoding="utf-8")
        rep_lo, _ = prose_checks.repair_reader_prose_artifacts(tex_lo, results=res_lo, output_dir=str(out_dir))
        assert "at the lower end of the trait continuum." in rep_lo
        assert released_facts._b70_conflicts(rep_lo, res_lo, {}, str(out_dir), ntex_lo) == []


def test_b70_3d_grm_across_items_scope_and_practice_calibration(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "We report the discrimination and threshold parameters across items, along with test information. "
        "We tabulate the item discrimination parameters and ordered thresholds across the items. "
        "For practice, the graded response parameters give assessment teams a defensible scoring model. "
        "In policy settings, the graded-response model parameters can provide a useful summary."
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert len([c for c in pre_c if c[0][0] == "grm-across-items-scope"]) == 4

        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rec["by_kind"].get("grm_across_items_scope", 0) == 4
        assert "We report the ranges of discrimination and threshold parameters across items" in rep
        assert "We report the ranges of item discrimination parameters and ordered thresholds across items." in rep
        assert "For practice, a graded response calibration gives assessment teams a defensible scoring model." in rep
        assert "a graded response calibration can provide a useful summary." in rep
        assert released_facts._b70_conflicts(rep, res, {}, str(out_dir), ntex) == []
        rep2, _ = prose_checks.repair_reader_prose_artifacts(rep, results=res, output_dir=str(out_dir))
        assert rep2 == rep


def test_b70_4a_numbers_small_nonzero_float_precision_only_when_active(tmp_path: Path) -> None:
    assert registry_resolver.active() is None
    assert numbers._format(4.165e-05, numbers.BOUNDED) == ".00"
    assert numbers._format(1.256e-05, numbers.FIT) == ".000"
    assert numbers._format(2.1e-07, numbers.BOUNDED) == ".00"

    with _activate(tmp_path):
        assert numbers._format(4.165e-05, numbers.BOUNDED) == ".00004"
        assert numbers._format(-4.165e-05, numbers.BOUNDED) == r"\ensuremath{-}.00004"
        assert numbers._format(1.256e-05, numbers.FIT) == ".00001"
        assert numbers._format(-1.256e-05, numbers.FIT) == r"\ensuremath{-}.00001"
        assert numbers._format(2.1e-07, numbers.BOUNDED) == ".0000"
        assert numbers._format(0.0, numbers.BOUNDED) == ".00"
        assert numbers._format(0.0002, numbers.P_VALUE) == ".000"


def test_b70_4b_dif_delta_r2_extremum_slug_harvesting_and_subset_exemption(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "\\section{Method}\n"
        "Base R facilities are used for the classical item statistics and the DIF models.\n"
        "\\section{Results}\n"
        "For the helplessness item the thresholds end at \\val{results.measurement_results.P4_grm.params.3.b.2}; "
        "for the worry-about-difficulty item they start at \\val{results.measurement_results.P4_grm.params.0.b.0}. "
        "Correlations peak at \\val{results.measurement_results.P1_ctt.items.2.item_total_r} for the nervous-doing-problems item, "
        "and discriminations peak at \\val{results.measurement_results.P4_grm.params.2.a} for the nervous-doing-problems item "
        "and \\val{results.measurement_results.P4_grm.params.2.b.2} for the nervousness item. "
        "The delta pseudo-$R^2$ values range from \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
        "for the helplessness item to \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2} "
        "for the anxious-about-failing item. "
        "The largest McFadden change among the six items is \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}, "
        "and the smallest is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
        "The smallest DIF effect belongs to item 4, at \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
        "Three items had p below .01, and the largest effect among the three was "
        "\\val{results.measurement_results.P5_dif.GRP_SEX.items.2.delta_pseudo_r2}."
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        assert "{.00004}" in ntex
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert len([c for c in pre_c if c[0][0] == "dif-delta-r2-extremum"]) == 3

        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rec["by_kind"].get("dif_delta_r2_extremum", 0) == 3
        assert (
            "range from \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2} "
            "for the worry-about-difficulty item to \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2} "
            "for the anxious-about-failing item."
        ) in rep
        assert "and the smallest is \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}." in rep
        assert "belongs to item 1, at \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}." in rep
        assert "among the three was \\val{results.measurement_results.P5_dif.GRP_SEX.items.2.delta_pseudo_r2}." in rep
        assert "classical item" in rep
        assert released_facts._b70_conflicts(rep, res, {}, str(out_dir), ntex) == []
        rep2, _ = prose_checks.repair_reader_prose_artifacts(rep, results=res, output_dir=str(out_dir))
        assert rep2 == rep


def test_b70_4c_invariance_change_statistics_tense_and_numeric_parity(tmp_path: Path) -> None:
    res = _demo_results()
    tex = (
        "\\subsection{Scalar Invariance}\n"
        "The scalar step held with a change in CFI of \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi} "
        "and a change in RMSEA of \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}. "
        "Both change statistics are negative, meaning that fit improved as constraints were added.\n\n"
        "In the writer draft, \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi} and "
        "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea} held. "
        "Both change statistics are negative, meaning that fit improved rather than degraded as constraints are added.\n\n"
        "For the numeric sensitivity ladder, metric and scalar steps gave "
        "\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi} and "
        "\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_rmsea}. "
        "Both step changes were negative, meaning fit improved as constraints were added.\n\n"
        "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
        "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), "
        "both change statistics are negative.\n"
    )
    assert registry_resolver.active() is None
    hw_out, _ = prose_checks.repair_reader_prose_artifacts(tex, results=res)
    assert hw_out == tex

    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        pre_c = released_facts._b70_conflicts(tex, res, {}, str(out_dir), ntex)
        assert len([c for c in pre_c if c[0][0] == "invariance-change-sign-or-direction"]) == 4

        rep, rec = prose_checks.repair_reader_prose_artifacts(tex, results=res, output_dir=str(out_dir))
        assert rec["by_kind"].get("invariance_change_sign", 0) == 4
        assert "decreases as constraints were added" not in rep
        assert "RMSEA decreased as constraints were added." in rep
        assert "RMSEA decreases as constraints are added." in rep
        assert "both change statistics remain well within the invariance thresholds." in rep
        assert sum(prose_style.contrast_family_member_counts(rep).values()) == 0
        assert released_facts._b70_conflicts(rep, res, {}, str(out_dir), ntex) == []
        rep2, _ = prose_checks.repair_reader_prose_artifacts(rep, results=res, output_dir=str(out_dir))
        assert rep2 == rep


def test_b70_commit3_writer_psychometrics_substitutions_and_hygiene() -> None:
    entries = dataset_texts.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]
    assert len(entries) == 4
    for idx in (0, 1):
        val = entries[idx][2]["any"]
        assert "manifest" not in val
        assert "registry" not in val

    joined_23 = entries[2][2]["any"] + "\n" + entries[3][2]["any"]
    assert "{" not in joined_23 or "{dataset}" in joined_23
    bad_braces = [m.group(0) for m in re.finditer(r"\{([^{}]*)\}", joined_23) if m.group(1) not in {"dataset", "sample_n", "waves"}]
    assert bad_braces == []
    hsls_like = re.findall(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", joined_23)
    assert [t for t in hsls_like if t not in {"W1", "W2", "W3", "W4"}] == []
    assert ("4-" + "point") not in joined_23
    assert ("NC" + "ES") not in joined_23
    assert not re.search(r"\bp1[ij]\b", joined_23, re.IGNORECASE)

    # Verify new Batch 70 prompt guardrails are present
    joined_norm = re.sub(r"\s+", " ", joined_23)
    assert "never write 'locked' in prose" in joined_norm
    assert "stays at or above" in joined_norm
    assert "delta_pseudo_r2" in joined_norm
    assert "negative delta_cfi" in joined_norm
    assert "extreme-item" in joined_norm or "highest-loading and lowest-loading" in joined_norm


def test_b70_diff_review_r1_dm1_dm4_ds1_ds3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        # DM1: "locked ... battery" leaves 0 'battery'/'locked' survivors; no stutter; 1-factor; predicative
        voc_in = (
            "The locked method battery is applied. "
            "The pre-specified locked model and pre-specified, locked scale are retained. "
            "A locked 1-factor model is estimated. "
            "The factor model was locked, and the invariance hierarchy is locked."
        )
        voc_out, _ = prose_checks.repair_pipeline_vocabulary(voc_in)
        assert prose_checks.pipeline_vocabulary_survivors(voc_out, [voc_out]) == []
        assert "pre-specified pre-specified" not in voc_out
        assert "A pre-specified 1-factor model is estimated." in voc_out
        assert "The factor model was pre-specified" in voc_out
        assert "the invariance hierarchy is pre-specified." in voc_out

        # DM2: plural "exceed" -> "are at least" (never "was at least"), past "exceeded" -> "was/were at least"
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        bm_in = (
            "Values in the central band exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}, "
            "and values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        bm_rep, _ = prose_checks.repair_reader_prose_artifacts(bm_in, results=res, output_dir=str(out_dir))
        assert "Values in the central band are at least" in bm_rep
        assert "Values in the central band was at least" not in bm_rep
        assert "Test information was at least" in bm_rep
        assert "values in the central band were at least" in bm_rep
        assert released_facts._b70_conflicts(bm_rep, res, {}, str(out_dir), ntex) == []

        # DM3: AMBIG non-scale value_labels, category_extremes slug isolation, comma/non-adjacent/subject designators, 11+ items, DS3 down to
        ambig_dr = {
            "analytic_n": 4190,
            "value_labels": {
                "OTHER_REV_VAR": {
                    "real_value_labels": {"1": "Strongly disagree", "2": "Agree", "3": "Disagree", "4": "Strongly agree"}
                }
            },
        }
        (out_dir / "data_report.json").write_text(json.dumps(ambig_dr), encoding="utf-8")
        dm3_tex = (
            "The anxious-about-failing item draws \\val{results.measurement_results.P1_ctt.category_extremes.1.max_pct} "
            "compared with \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}. "
            "For the worry-about-difficulty item, missingness is \\val{results.measurement_results.P1_ctt.items.0.mean}. "
            "The worry-about-poor-marks item draws the largest Strongly agree share at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}. "
            "In this sample, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} of respondents "
            "on the worry-about-poor-marks item chose Strongly agree, the largest such share. "
            "The helplessness item shows the smallest DIF effect at "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}, "
            "for the helplessness item. "
            "The DIF delta pseudo-$R^2$ values run from \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2} "
            "for the anxious-about-failing item down to \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
            "for the helplessness item."
        )
        assert len(released_facts._b70_conflicts(dm3_tex, res, ambig_dr, str(out_dir), ntex)) >= 5
        dm3_rep, _ = prose_checks.repair_reader_prose_artifacts(dm3_tex, results=res, output_dir=str(out_dir))
        assert "The anxious-about-failing item draws the largest Strongly agree share at \\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}." in dm3_rep
        assert "of respondents on the anxious-about-failing item chose Strongly agree, the largest such share." in dm3_rep
        assert "The worry-about-difficulty item shows the smallest DIF effect at \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}." in dm3_rep
        assert "is \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}, for the worry-about-difficulty item." in dm3_rep
        assert "down to \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2} for the worry-about-difficulty item." in dm3_rep
        assert released_facts._b70_conflicts(dm3_rep, res, ambig_dr, str(out_dir), ntex) == []

        # 11-item TIMSS-like ordinal designator (ti = 10 -> "eleventh")
        res11 = copy.deepcopy(res)
        dif_items11 = res11["measurement_results"]["P5_dif"]["GRP_SEX"]["items"]
        for extra_i in range(6, 11):
            dif_items11.append(
                {
                    "item": f"IT_Q{chr(ord('A') + extra_i)}",
                    "delta_pseudo_r2": 1e-05 if extra_i == 10 else 0.002,
                    "p_overall": 0.5,
                    "flagged": False,
                }
            )
        ntex11, _ = _render_ntex_and_vals(res11)
        (out_dir / "numbers.tex").write_text(ntex11, encoding="utf-8")
        ord11_tex = "The smallest DIF effect is the second item's \\val{results.measurement_results.P5_dif.GRP_SEX.items.1.delta_pseudo_r2}."
        ord11_rep, _ = prose_checks.repair_reader_prose_artifacts(ord11_tex, results=res11, output_dir=str(out_dir))
        assert "the eleventh item's \\val{results.measurement_results.P5_dif.GRP_SEX.items.10.delta_pseudo_r2}." in ord11_rep
        assert released_facts._b70_conflicts(ord11_rep, res11, {}, str(out_dir), ntex11) == []

        # Restore 6-item numbers.tex for DM4, DS1, DS2
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # DM4: soft-\n wrap tense harmony, mixed P6 + P6_numeric paragraph, Pattern B "step changes", and failed positive step
        dm4_tex = (
            "\\subsection{Invariance}\n"
            "At the scalar step, \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi} and "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea} held, while under the numeric "
            "ladder \\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi} held. "
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), both step changes are negative. "
            "Both change statistics\nare negative, meaning that fit\nimproved as\nconstraints were added.\n"
        )
        assert len(released_facts._b70_conflicts(dm4_tex, res, {}, str(out_dir), ntex)) == 2
        dm4_rep, _ = prose_checks.repair_reader_prose_artifacts(dm4_tex, results=res, output_dir=str(out_dir))
        assert "both step changes remain well within the invariance thresholds." in dm4_rep
        assert "RMSEA decreased as constraints were added." in dm4_rep
        assert "decreases as" not in dm4_rep
        assert released_facts._b70_conflicts(dm4_rep, res, {}, str(out_dir), ntex) == []

        res_fail_pos = copy.deepcopy(res)
        st2 = res_fail_pos["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]
        st2["holds"] = False
        st2["delta_cfi"] = 0.004
        st2["delta_rmsea"] = 0.022
        ntex_fp, _ = _render_ntex_and_vals(res_fail_pos)
        (out_dir / "numbers.tex").write_text(ntex_fp, encoding="utf-8")
        fp_tex = (
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), both change statistics are negative."
        )
        fp_rep, _ = prose_checks.repair_reader_prose_artifacts(fp_tex, results=res_fail_pos, output_dir=str(out_dir))
        assert "both change statistics are positive." in fp_rep
        assert "differ in sign" not in fp_rep
        assert released_facts._b70_conflicts(fp_rep, res_fail_pos, {}, str(out_dir), ntex_fp) == []

        # DS1 & DS2: cross-clause S_k non-superlative spared, bare "Both worry items" caught, past-tense "preserved"/"kept" caught
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        ds_tex = (
            "The two worry items share similar wording, whereas the helplessness item has the smallest share. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale.\n\n"
            "Both worry items show the largest Strongly agree shares at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.\n\n"
            "The numeric-scored sensitivity model converged. "
            "The numeric model preserved the rank order of the two extreme items, while fit shifted slightly."
        )
        ds_pre = released_facts._b70_conflicts(ds_tex, res, {}, str(out_dir), ntex)
        assert len(ds_pre) == 2
        ds_rep, _ = prose_checks.repair_reader_prose_artifacts(ds_tex, results=res, output_dir=str(out_dir))
        assert "The two worry items share similar wording, whereas" in ds_rep
        assert "Two of the items show the largest Strongly agree shares" in ds_rep
        assert "retained the same lowest-loading item and shifted the highest-loading item, while fit shifted slightly." in ds_rep
        assert released_facts._b70_conflicts(ds_rep, res, {}, str(out_dir), ntex) == []
        ds_rep2, _ = prose_checks.repair_reader_prose_artifacts(ds_rep, results=res, output_dir=str(out_dir))
        assert ds_rep2 == ds_rep

        kept_only_tex = "The MLR sensitivity model converged. The MLR sensitivity model kept the same highest-loading item."
        assert len(released_facts._b70_conflicts(kept_only_tex, res, {}, str(out_dir), ntex)) == 1
        kept_rep, _ = prose_checks.repair_reader_prose_artifacts(kept_only_tex, results=res, output_dir=str(out_dir))
        assert kept_rep == "The MLR sensitivity model converged. The MLR sensitivity model shifted the highest-loading item."
        assert released_facts._b70_conflicts(kept_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r2_m1_m3_s1_s2(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R2-M3: pre-specified [and ]locked ... battery -> fixed analysis plan (0 survivors), and locked and pre-specified
        voc_r2 = (
            "The pre-specified locked method battery is applied. "
            "The pre-specified and locked analysis battery was used. "
            "The model was locked and pre-specified."
        )
        voc_r2_out, _ = prose_checks.repair_pipeline_vocabulary(voc_r2)
        assert prose_checks.pipeline_vocabulary_survivors(voc_r2_out, [voc_r2_out]) == []
        assert "pre-specified and pre-specified" not in voc_r2_out
        assert "The fixed analysis plan is applied." in voc_r2_out
        assert "The model was pre-specified." in voc_r2_out

        # R2-M1: plural "surpass" -> "are at least" (never "is at least") & soft-\n plural "exceeded" -> "were at least"
        m1_tex = (
            "Values in the central band surpass \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}, "
            "and test information surpasses \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Values in the central\nband exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m1_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_tex, results=res, output_dir=str(out_dir))
        assert "Values in the central band are at least" in m1_rep
        assert "Values in the central band is at least" not in m1_rep
        assert "test information is at least" in m1_rep
        assert "Values in the central\nband were at least" in m1_rep
        assert released_facts._b70_conflicts(m1_rep, res, {}, str(out_dir), ntex) == []

        # R2-M2: >65-char soft-wrapped as_cl (normalized without mid-clause truncation, past tense harmony) & soft-\n "step\nchanges"
        m2_tex = (
            "\\subsection{Invariance}\n"
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), both step\nchanges are negative. "
            "Both change statistics are negative, meaning that fit improved as metric and scalar equality\n"
            "constraints across all 6 scale items were added."
        )
        assert len(released_facts._b70_conflicts(m2_tex, res, {}, str(out_dir), ntex)) == 2
        m2_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_tex, results=res, output_dir=str(out_dir))
        assert "both step changes remain well within the invariance thresholds." in m2_rep
        assert "itemswere" not in m2_rep
        assert "RMSEA decreased as metric and scalar equality constraints across all 6 scale items were added." in m2_rep
        assert released_facts._b70_conflicts(m2_rep, res, {}, str(out_dir), ntex) == []

        # R2-S1: no double-flagging with B66-4, len(own_codes)==1 spared, post-\val "appearing on the two worry items" caught
        s1_dual = (
            "The two worry items show the strongest endorsement, with the largest Strongly agree shares at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        )
        rf_dual = released_facts.claim_number_conflict_findings(s1_dual, ntex, [], res, output_dir=str(out_dir))
        assert len(rf_dual) == 1
        s1_dual_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_dual, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(s1_dual_rep, ntex, [], res, output_dir=str(out_dir)) == []

        s1_more = (
            "The two worry items far exceed the weakest item (\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}). "
            "In this sample, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} are the largest Strongly agree shares, "
            "appearing on the two worry items."
        )
        assert len(released_facts._b70_conflicts(s1_more, res, {}, str(out_dir), ntex)) == 1
        s1_more_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_more, results=res, output_dir=str(out_dir))
        assert "The two worry items far exceed the weakest item" in s1_more_rep
        assert "appearing on two of the items." in s1_more_rep
        assert released_facts._b70_conflicts(s1_more_rep, res, {}, str(out_dir), ntex) == []

        # R2-S2: parenthetical ", on/for the <slug> item," drops closing comma when target item has no harvested slug, and soft-\n direct_re
        s2_no_slug = (
            "In this sample, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} of respondents, "
            "on the worry-about-poor-marks item, chose Strongly agree, the largest such share. "
            "The smallest DIF effect, \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}, "
            "for the helplessness item, is negligible."
        )
        s2_ns_rep, _ = prose_checks.repair_reader_prose_artifacts(s2_no_slug, results=res, output_dir=str(out_dir))
        assert "of respondents chose Strongly agree" in s2_ns_rep
        assert "of respondents, chose" not in s2_ns_rep
        assert "\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2} is negligible." in s2_ns_rep
        assert released_facts._b70_conflicts(s2_ns_rep, res, {}, str(out_dir), ntex) == []

        s2_wrap_harvest = (
            "Item missingness is \\val{results.measurement_results.P1_ctt.items.0.mean}\nfor the worry-about-difficulty\nindicator. "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}, for the helplessness indicator."
        )
        s2_wh_rep, _ = prose_checks.repair_reader_prose_artifacts(s2_wrap_harvest, results=res, output_dir=str(out_dir))
        assert "for the worry-about-difficulty indicator." in s2_wh_rep
        assert released_facts._b70_conflicts(s2_wh_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r3_m1_m4_s1_s2(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R3-S1: possessive/plural determiners before pre-specified locked ... battery
        voc_r3 = (
            "This study's pre-specified locked method battery is applied. "
            "Our pre-specified locked method battery and these pre-specified locked analysis batteries ran."
        )
        voc_r3_out, _ = prose_checks.repair_pipeline_vocabulary(voc_r3)
        assert prose_checks.pipeline_vocabulary_survivors(voc_r3_out, [voc_r3_out]) == []
        assert "This study's fixed analysis plan is applied." in voc_r3_out
        assert "Our fixed analysis plan and these fixed analysis plans ran." in voc_r3_out

        # R3-M1: multi-clause B70-2b preserves non-superlative Clause 1 & repairs multiple false NPs in Pass 1 (POST_RF==0, IDEM==True)
        m1_a = (
            "The two worry items share similar wording, whereas the two nervous items show the strongest endorsement at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        )
        m1_a_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_a, results=res, output_dir=str(out_dir))
        assert "The two worry items share similar wording, whereas two of the items show the strongest endorsement" in m1_a_rep
        assert released_facts.claim_number_conflict_findings(m1_a_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_a_rep, results=res, output_dir=str(out_dir))[0] == m1_a_rep

        m1_b = (
            "The strongest endorsement appears on the two worry items; specifically, both worry items reach "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        )
        m1_b_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_b, results=res, output_dir=str(out_dir))
        assert "appears on two of the items; specifically, two of the items reach" in m1_b_rep
        assert released_facts.claim_number_conflict_findings(m1_b_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_b_rep, results=res, output_dir=str(out_dir))[0] == m1_b_rep

        m1_safe = (
            "The two worry items share similar wording, whereas "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} are the two largest Strongly agree shares."
        )
        assert released_facts.claim_number_conflict_findings(m1_safe, ntex, [], res, output_dir=str(out_dir)) == []

        # R3-M2: singular subject with plural prepositional modifier -> "was at least" (never "were at least")
        m2_tex = (
            "Test information across the central bands exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Information at all grid points in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Precision across latent trait levels surpassed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m2_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_tex, results=res, output_dir=str(out_dir))
        assert "were at least" not in m2_rep
        assert m2_rep.count("was at least") == 3
        assert released_facts._b70_conflicts(m2_rep, res, {}, str(out_dir), ntex) == []

        # R3-M3: serial comma inside as_cl -> "decreased ... were added", % comment inside as_cl, and past-tense Pattern A/B
        m3_tex = (
            "\\subsection{Invariance}\n"
            "The scalar step held (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}). "
            "Both change statistics are negative, meaning that fit improved as metric, scalar, and strict constraints were added. "
            "Both change statistics are negative, meaning that fit improved as metric % inline note\n"
            "and scalar constraints were added. "
            "Both step changes were negative."
        )
        m3_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_tex, results=res, output_dir=str(out_dir))
        assert "RMSEA decreased as metric, scalar, and strict constraints were added." in m3_rep
        assert "RMSEA decreased as metric and scalar constraints were added." in m3_rep
        assert "% inline note" not in m3_rep
        assert "Both step changes remained well within the invariance thresholds." in m3_rep
        assert "decreases as" not in m3_rep
        assert released_facts._b70_conflicts(m3_rep, res, {}, str(out_dir), ntex) == []

        res_fail = copy.deepcopy(res)
        res_fail["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["holds"] = False
        ntex_f, _ = _render_ntex_and_vals(res_fail)
        (out_dir / "numbers.tex").write_text(ntex_f, encoding="utf-8")
        m3_fail = (
            "\\subsection{Invariance}\n"
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
            "Both step changes were negative, meaning that fit improved as constraints were added."
        )
        m3_fail_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_fail, results=res_fail, output_dir=str(out_dir))
        assert "exceeded the invariance tolerance as constraints were added." in m3_fail_rep
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R3-M4 & R3-S2: parenthesized designators, DIF range commas/parens, % comment preservation, & non-redundant shared subject
        m4_tex = (
            "Item means start at \\val{results.measurement_results.P1_ctt.items.0.mean} (for the worry-about-difficulty item) "
            "and \\val{results.measurement_results.P1_ctt.items.5.mean} (for the anxious-about-failing item). "
            "The worry-about-poor-marks item % inline comment kept\n"
            "draws the largest Strongly agree share at \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}. "
            "The largest Strongly agree share is \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} "
            "(for the worry-about-poor-marks item). "
            "The helplessness item carries the smallest Strongly agree share at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} and the largest Disagree share at "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}. "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
            "(for the helplessness item). "
            "The delta pseudo-$R^2$ values range from \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}, "
            "for the helplessness item, to \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}, "
            "for the anxious-about-failing item."
        )
        assert len(released_facts._b70_conflicts(m4_tex, res, {}, str(out_dir), ntex)) == 5
        m4_rep, _ = prose_checks.repair_reader_prose_artifacts(m4_tex, results=res, output_dir=str(out_dir))
        assert "% inline comment kept\n" in m4_rep
        assert "(for the anxious-about-failing item)" in m4_rep
        assert "(for the worry-about-poor-marks item)" not in m4_rep
        assert "and the largest Disagree share at \\val{results.measurement_results.P1_ctt.items.3.response_distribution.3}." in m4_rep
        assert "(for item 4)" not in m4_rep
        assert "\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2} (for the worry-about-difficulty item)." in m4_rep
        assert "from \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}, for the worry-about-difficulty item, to" in m4_rep
        assert released_facts._b70_conflicts(m4_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r4_m2_m4_s1_s3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R4-S1: bare space in "locked pre-specified" never stutters
        voc_r4 = (
            "The locked pre-specified model is retained. "
            "The locked pre-specified analysis battery ran."
        )
        voc_r4_out, _ = prose_checks.repair_pipeline_vocabulary(voc_r4)
        assert prose_checks.pipeline_vocabulary_survivors(voc_r4_out, [voc_r4_out]) == []
        assert "pre-specified pre-specified" not in voc_r4_out
        assert "The pre-specified model is retained." in voc_r4_out
        assert "The fixed analysis plan ran." in voc_r4_out

        # R4-M2: 1-macro-per-clause split sentences & contrastive S_{k+1} spared
        m2_split = (
            "The two worry items exceed \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}, "
            "whereas the anxious-about-failing item shows the strongest endorsement at "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
            "Both worry items exceed \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}, "
            "whereas the anxious-about-failing item has the largest Strongly agree share at "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
            "The two worry items clear \\val{results.measurement_results.P1_ctt.items.2.response_distribution.1}; "
            "the weakest endorsement is \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}."
        )
        assert released_facts.claim_number_conflict_findings(m2_split, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_split, results=res, output_dir=str(out_dir))[0] == m2_split

        m2_contrast_nxt = (
            "The two worry items show the strongest endorsement among worry statements. "
            "By contrast, \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} mark the overall minimum and maximum."
        )
        assert released_facts.claim_number_conflict_findings(m2_contrast_nxt, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_contrast_nxt, results=res, output_dir=str(out_dir))[0] == m2_contrast_nxt

        # R4-M3: perfect auxiliaries ("has/have/had been at least"), "cannot exceed" spared, & >40-char plural subject modifier
        m3_grm = (
            "Test information has exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values in the central band have exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Prior information had surpassed \\val{results.measurement_results.P4_grm.min_info}. "
            "Tail information cannot exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values across the narrower one-standard-deviation central band exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m3_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_grm, results=res, output_dir=str(out_dir))
        assert "has been at least" in m3_rep
        assert "have been at least" in m3_rep
        assert "had been at least" in m3_rep
        assert "Tail information cannot exceed" in m3_rep
        assert "Values across the narrower one-standard-deviation central band were at least" in m3_rep
        assert released_facts._b70_conflicts(m3_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_rep, results=res, output_dir=str(out_dir))[0] == m3_rep

        # R4-M4: comma before "as constraints were added" never emits duplicate clause or tense clash
        m4_inv = (
            "\\subsection{Invariance}\n"
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), "
            "both change statistics are negative, meaning that fit improved, as constraints were added."
        )
        m4_inv_rep, _ = prose_checks.repair_reader_prose_artifacts(m4_inv, results=res, output_dir=str(out_dir))
        assert "and RMSEA decreased, as constraints were added." in m4_inv_rep
        assert "constraints are added" not in m4_inv_rep
        assert released_facts._b70_conflicts(m4_inv_rep, res, {}, str(out_dir), ntex) == []

        # R4-S2: soft-\n 2-item plural pair spared & % comments preserved before post-\val designators
        s2_pair = (
            "Items 5 and 6\ndraw the largest share of Strongly agree responses, at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        )
        assert released_facts._b70_conflicts(s2_pair, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(s2_pair, results=res, output_dir=str(out_dir))[0] == s2_pair

        s2_cmt = (
            "Item means start at \\val{results.measurement_results.P1_ctt.items.0.mean} (for the worry-about-difficulty item) "
            "and \\val{results.measurement_results.P1_ctt.items.5.mean} (for the anxious-about-failing item). "
            "The largest Strongly agree share is \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} % keep ctt comment\n"
            "(for the worry-about-poor-marks item). "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} % keep dif comment\n"
            "(for the helplessness item)."
        )
        s2_cmt_rep, _ = prose_checks.repair_reader_prose_artifacts(s2_cmt, results=res, output_dir=str(out_dir))
        assert "% keep ctt comment\n(for the anxious-about-failing item)." in s2_cmt_rep
        assert "% keep dif comment\n(for the worry-about-difficulty item)." in s2_cmt_rep
        assert released_facts._b70_conflicts(s2_cmt_rep, res, {}, str(out_dir), ntex) == []

        # R4-S3: negated 3a, 3c, and 4b claims spared
        s3_neg = (
            "The numeric model cannot preserve the rank order of the two extreme items. "
            "The conditional standard error does not reach \\val{results.measurement_results.P4_grm.conditional_se_max} "
            "at the low end of the trait continuum. "
            "Item 4 is not the smallest DIF effect (\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2})."
        )
        assert released_facts._b70_conflicts(s3_neg, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(s3_neg, results=res, output_dir=str(out_dir))[0] == s3_neg


def test_b70_diff_review_r5_m1_m4_s1_s2(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R5-M1: Each of ... was, serial/appositive commas ... was, intro prep + plural ... were, adverbs & negations
        m1_grm = (
            "Each of the values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information across the narrow, moderate, and central bands exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information, unlike tail error estimates, exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Across the central band, values in the focal grid exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information has consistently exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "Tail information does not always exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "No tail point exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m1_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_grm, results=res, output_dir=str(out_dir))
        assert "Each of the values in the central band was at least" in m1_rep
        assert "Test information across the narrow, moderate, and central bands was at least" in m1_rep
        assert "Test information, unlike tail error estimates, was at least" in m1_rep
        assert "Across the central band, values in the focal grid were at least" in m1_rep
        assert "has consistently been at least" in m1_rep
        assert "Tail information does not always exceed" in m1_rep
        assert "No tail point exceeds" in m1_rep
        assert released_facts._b70_conflicts(m1_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_rep, results=res, output_dir=str(out_dir))[0] == m1_rep

        # R5-M2: introductory "With no..." / "Even without..." / "Despite not..." does not blind B70-3c
        m2_se = (
            "With no ceiling effect, the conditional standard error rises to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum. "
            "Even without item pruning, the conditional standard error reaches "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum. "
            "Despite not trimming outliers, the conditional standard error climbs to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum."
        )
        assert len(released_facts._b70_conflicts(m2_se, res, {}, str(out_dir), ntex)) == 3
        m2_se_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_se, results=res, output_dir=str(out_dir))
        assert m2_se_rep.count("at the upper end of the trait continuum.") == 3
        assert released_facts._b70_conflicts(m2_se_rep, res, {}, str(out_dir), ntex) == []

        # R5-M3: true top-2 worry scale with range / opposite-pole S_{k+1} & verb-negated clauses spared
        res_true_worry = copy.deepcopy(res)
        res_true_worry["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["1"] = 26.10
        res_true_worry["measurement_results"]["P1_ctt"]["items"][4]["response_distribution"]["1"] = 24.95
        res_true_worry["measurement_results"]["P1_ctt"]["items"][5]["response_distribution"]["1"] = 19.20
        res_true_worry["measurement_results"]["P1_ctt"]["category_extremes"]["1"] = {
            "max_pct": 26.10, "max_item": "ITEM_Q01",
            "second_pct": 24.95, "second_item": "ITEM_Q05",
            "min_pct": 10.68, "min_item": "ITEM_Q04",
        }
        ntex_tw, _ = _render_ntex_and_vals(res_true_worry)
        (out_dir / "numbers.tex").write_text(ntex_tw, encoding="utf-8")
        m3_true_list = [
            "The two worry items show the strongest endorsement. Across the six items, Strongly agree shares range from "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} to "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1}.",
            "The two worry items show the strongest endorsement. Across the scale, the smallest Strongly agree share is "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}, and the largest is "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1}.",
            "The two worry items show the strongest endorsement. Strongly agree endorsement spans from "
            "\\val{results.measurement_results.P1_ctt.category_extremes.1.min_pct} to "
            "\\val{results.measurement_results.P1_ctt.category_extremes.1.max_pct}.",
            "Strongly agree shares range from \\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} to "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1}, with the two worry items showing "
            "the strongest endorsement.",
        ]
        for s_tw in m3_true_list:
            assert released_facts.claim_number_conflict_findings(s_tw, ntex_tw, [], res_true_worry, output_dir=str(out_dir)) == []
            assert prose_checks.repair_reader_prose_artifacts(s_tw, results=res_true_worry, output_dir=str(out_dir))[0] == s_tw
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        m3_neg = (
            "The two worry items do not show the strongest endorsement; instead, "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "The strongest endorsement cannot be attributed to the two worry items; "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} lead the scale."
        )
        assert released_facts.claim_number_conflict_findings(m3_neg, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_neg, results=res, output_dir=str(out_dir))[0] == m3_neg

        # R5-M4: verb-negated / whether-clause 2a, 3a, 3d, 4b spared, and colon-split 2a repaired
        m4_neg = (
            "The worry-about-poor-marks item does not draw the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "The helplessness item does not show the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "Item 4 cannot be called the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "We test whether the numeric model preserves the rank order of the two extreme items. "
            "The numeric model does not strictly preserve the rank order of the two extreme items. "
            "Without item-level appendices, we cannot report the discrimination and threshold parameters across items."
        )
        assert released_facts._b70_conflicts(m4_neg, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m4_neg, results=res, output_dir=str(out_dir))[0] == m4_neg

        m4_colon = (
            "For the worry-about-poor-marks item, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} "
            "of respondents chose Strongly agree, the largest such share: for the anxious-about-failing item the "
            "corresponding share is \\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
        )
        assert len(released_facts._b70_conflicts(m4_colon, res, {}, str(out_dir), ntex)) == 1
        m4_colon_rep, _ = prose_checks.repair_reader_prose_artifacts(m4_colon, results=res, output_dir=str(out_dir))
        assert "the second-largest such share:" in m4_colon_rep
        assert released_facts._b70_conflicts(m4_colon_rep, res, {}, str(out_dir), ntex) == []

        # R5-S1: step-named metric sentence spared, "under constrained loadings" stays present tense, and "has/had been locked"
        s1_inv = (
            "\\subsection{Invariance}\n"
            "Metric and scalar steps yielded \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi} "
            "and \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}. "
            "At the metric step, both change statistics are negative. "
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), "
            "both change statistics are negative, meaning that fit improved under constrained loadings."
        )
        assert len(released_facts._b70_conflicts(s1_inv, res, {}, str(out_dir), ntex)) == 1
        s1_inv_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_inv, results=res, output_dir=str(out_dir))
        assert "At the metric step, both change statistics are negative." in s1_inv_rep
        assert "and RMSEA decreases under constrained loadings." in s1_inv_rep
        assert released_facts._b70_conflicts(s1_inv_rep, res, {}, str(out_dir), ntex) == []

        s1_voc = "The single-factor model has been locked, and the specification had been locked before estimation."
        s1_voc_out, _ = prose_checks.repair_pipeline_vocabulary(s1_voc)
        assert prose_checks.pipeline_vocabulary_survivors(s1_voc_out, [s1_voc_out]) == []
        assert "has been pre-specified" in s1_voc_out
        assert "had been pre-specified before estimation." in s1_voc_out

        # R5-S2: dropped designator after % comment before punctuation leaves zero horizontal space before "%"
        s2_no_slug = (
            "The largest Strongly agree share is \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} % keep ctt cmt\n"
            "(for the worry-about-poor-marks item). "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} % keep dif cmt\n"
            "(for the helplessness item)."
        )
        s2_ns_rep, _ = prose_checks.repair_reader_prose_artifacts(s2_no_slug, results=res, output_dir=str(out_dir))
        assert "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}% keep ctt cmt\n." in s2_ns_rep
        assert "\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}% keep dif cmt\n." in s2_ns_rep
        assert released_facts._b70_conflicts(s2_ns_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r6_m1_m4_s1(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R6-M1: 3-clause ", and" stale-offset fix, far/well/does/do/did, "at and above", parenthetical neg, & "without item pruning"
        m1_tex = (
            "Tail error rose, and precision held steady, and values in the central band exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Precision rose, and curves remained smooth, and test information across the central bands exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information has far exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information will well exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information far exceeds \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information does exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "Values in the central band did exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information without item pruning exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "Values at and above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} occur across the central band. "
            "Tail information does not, across the central band, exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m1_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_tex, results=res, output_dir=str(out_dir))
        assert "and values in the central band were at least" in m1_rep
        assert "and test information across the central bands was at least" in m1_rep
        assert "Test information has been at least" in m1_rep
        assert "Test information will be at least" in m1_rep
        assert "Test information is at least" in m1_rep
        assert "Values in the central band were at least" in m1_rep
        assert "Test information without item pruning was at least" in m1_rep
        assert "Values at and above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} occur" in m1_rep
        assert "Tail information does not, across the central band, exceed" in m1_rep
        assert released_facts._b70_conflicts(m1_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_rep, results=res, output_dir=str(out_dir))[0] == m1_rep

        # R6-M2: true top-2 worry items + non-extremum S_{k+1} spared, and "Unlike weakest...", "without weighting", ", not homework" caught
        res_tw = copy.deepcopy(res)
        res_tw["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["1"] = 26.10
        res_tw["measurement_results"]["P1_ctt"]["items"][4]["response_distribution"]["1"] = 24.95
        res_tw["measurement_results"]["P1_ctt"]["items"][5]["response_distribution"]["1"] = 19.20
        ntex_tw, _ = _render_ntex_and_vals(res_tw)
        (out_dir / "numbers.tex").write_text(ntex_tw, encoding="utf-8")
        for s_ok in (
            "The two worry items show the strongest endorsement. The tense and nervous items follow at "
            "\\val{results.measurement_results.P1_ctt.items.1.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.1}.",
            "The two worry items show the strongest endorsement. At the low end, the nervous and helpless items draw "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1}.",
            "The two worry items show the strongest endorsement. Strongly agree shares span "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.1} to "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1}.",
        ):
            assert released_facts.claim_number_conflict_findings(s_ok, ntex_tw, [], res_tw, output_dir=str(out_dir)) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok, results=res_tw, output_dir=str(out_dir))[0] == s_ok
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        for s_bad in (
            "Unlike the weakest item, the two worry items show the strongest endorsement at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.",
            "The two worry items show the strongest endorsement without weighting at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.",
            "The strongest endorsement of anxiety appears on the two worry items, not the homework items. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} chose Strongly agree.",
        ):
            assert len(released_facts.claim_number_conflict_findings(s_bad, ntex, [], res, output_dir=str(out_dir))) >= 1
            sb_rep, _ = prose_checks.repair_reader_prose_artifacts(s_bad, results=res, output_dir=str(out_dir))
            assert released_facts.claim_number_conflict_findings(sb_rep, ntex, [], res, output_dir=str(out_dir)) == []
            assert prose_checks.repair_reader_prose_artifacts(sb_rep, results=res, output_dir=str(out_dir))[0] == sb_rep

        # R6-M3: intro-phrase subjects ("In this sample, the ... item"), parenthetical negations, 4b range negations, & un-comma'd without/with no
        m3_pos = (
            "In this sample, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Overall, the helplessness item shows the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "Without sample weights the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "With no DIF flags the smallest effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
            "Without item pruning the conditional standard error rises to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} with no floor effect at the low end of the trait continuum. "
            "Without sampling weights the numeric model preserves the rank order of the two extreme items. "
            "In models without covariates we report the discrimination and threshold parameters across items."
        )
        assert len(released_facts._b70_conflicts(m3_pos, res, {}, str(out_dir), ntex)) == 7
        m3_pos_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_pos, results=res, output_dir=str(out_dir))
        assert "In this sample, item 6 draws" in m3_pos_rep
        assert "Overall, item 1 shows" in m3_pos_rep
        assert released_facts.claim_number_conflict_findings(m3_pos_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_pos_rep, results=res, output_dir=str(out_dir))[0] == m3_pos_rep

        m3_neg = (
            "The worry-about-poor-marks item does not, in this sample, draw the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "We test whether the worry-about-poor-marks item, at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}, draws the largest Strongly agree share. "
            "The DIF delta pseudo-$R^2$ values do not range from "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} to "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}. "
            "We check whether DIF delta pseudo-$R^2$ values range from "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} to "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}. "
            "The helplessness item does not, in this group, show the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "The numeric model does not, under MLR estimation, preserve the rank order of the two extreme items. "
            "The conditional standard error does not, even in small subsamples, reach "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum. "
            "We do not, in the main text, report the discrimination and threshold parameters across items."
        )
        assert released_facts.claim_number_conflict_findings(m3_neg, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_neg, results=res, output_dir=str(out_dir))[0] == m3_neg

        # R6-M4: Under/When metric..., Moving from metric to scalar..., "it is not true that both...", & "when constrained invariance holds"
        m4_inv = (
            "\\subsection{Invariance}\n"
            "Metric and scalar steps yielded \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi} "
            "and \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}. "
            "Under metric invariance, both change statistics are negative. "
            "When metric constraints are imposed, both change statistics are negative. "
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), "
            "it is not true that both change statistics are negative. "
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), "
            "both change statistics are negative, meaning that fit improved when constrained invariance holds across groups."
        )
        assert len(released_facts._b70_conflicts(m4_inv, res, {}, str(out_dir), ntex)) == 1
        m4_inv_rep, _ = prose_checks.repair_reader_prose_artifacts(m4_inv, results=res, output_dir=str(out_dir))
        assert "Under metric invariance, both change statistics are negative." in m4_inv_rep
        assert "When metric constraints are imposed, both change statistics are negative." in m4_inv_rep
        assert "it is not true that both change statistics are negative." in m4_inv_rep
        assert "and RMSEA decreases when constrained invariance holds across groups." in m4_inv_rep
        assert released_facts._b70_conflicts(m4_inv_rep, res, {}, str(out_dir), ntex) == []

        res_sc_neg = copy.deepcopy(res)
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 0.001
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.0003
        ntex_sn, _ = _render_ntex_and_vals(res_sc_neg)
        (out_dir / "numbers.tex").write_text(ntex_sn, encoding="utf-8")
        sc_ok = (
            "\\subsection{Invariance}\n"
            "Metric and scalar steps yielded \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi} "
            "and \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}. "
            "Moving from metric to scalar invariance, both change statistics are negative."
        )
        assert released_facts._b70_conflicts(sc_ok, res_sc_neg, {}, str(out_dir), ntex_sn) == []
        assert prose_checks.repair_reader_prose_artifacts(sc_ok, results=res_sc_neg, output_dir=str(out_dir))[0] == sc_ok
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R6-S1: intervening words before "% comment\n(for the ... item)." leave zero space before "%"
        s1_mid = (
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
            "in magnitude % keep dif cmt\n(for the helplessness item). "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
            "in size , % keep dif2 cmt\nfor the helplessness item."
        )
        s1_mid_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_mid, results=res, output_dir=str(out_dir))
        assert "in magnitude% keep dif cmt\n." in s1_mid_rep
        assert "in size% keep dif2 cmt\n." in s1_mid_rep
        assert released_facts._b70_conflicts(s1_mid_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r7_m1_m4_s1(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R7-M1: comma-pairing shift negations, negative-inversion openers, contractions, & subordinate/relative clauses
        m1_true_neg = (
            "However, the worry-about-poor-marks item does not, in this sample, draw the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Moreover, we test whether, in this sample, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "However, tail information does not, across the central band, exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "At the low end of the trait continuum, the conditional standard error does not, in this sample, reach "
            "\\val{results.measurement_results.P4_grm.conditional_se_max}. "
            "However, the numeric model does not, under MLR estimation, preserve the rank order of the two extreme items. "
            "However, we do not, in the main text, report the discrimination and threshold parameters across items. "
            "However, the helplessness item does not, in this group, show the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "However, the DIF delta pseudo-$R^2$ values do not, in this group, range from "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} to "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}. "
            "In no subgroup, in this sample, does the worry-about-poor-marks item draw the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "At no point, however, does tail information exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information hasn't exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Item 4 isn't the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2})."
        )
        assert released_facts.claim_number_conflict_findings(m1_true_neg, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_true_neg, results=res, output_dir=str(out_dir))[0] == m1_true_neg

        m1_false_pos = (
            "However, the worry-about-poor-marks item, which is not reverse-coded, draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "However, test information, which is not constant, exceeds "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Overall, the two worry items, not the homework items, show the strongest endorsement at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
            "The two worry items --- not the homework items --- show the strongest endorsement at "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}. "
            "Although the ordinal model does not pass RMSEA, the numeric model preserves the rank order of the two extreme items. "
            "Because sampling weights are not available, we report the discrimination and threshold parameters across items. "
            "While DIF is not statistically significant, the smallest DIF effect is "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
            "When missingness is not listwise, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Since extreme categories are not sparse, the conditional standard error rises to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum."
        )
        assert len(released_facts._b70_conflicts(m1_false_pos, res, {}, str(out_dir), ntex)) == 9
        m1_fp_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_false_pos, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(m1_fp_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_fp_rep, results=res, output_dir=str(out_dir))[0] == m1_fp_rep

        # R7-M2: un-comma'd "In the analytic sample the <slug> item", clean slug harvest, soft-\n / 2-comma intros, & mid-clause pre-\val slugs
        m2_uncomma = (
            "In the analytic sample the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1})."
        )
        m2_uc_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_uncomma, results=res, output_dir=str(out_dir))
        assert "In the analytic sample item 6 draws" in m2_uc_rep
        assert "In item 6 draws" not in m2_uc_rep
        assert released_facts.claim_number_conflict_findings(m2_uc_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_uc_rep, results=res, output_dir=str(out_dir))[0] == m2_uc_rep

        m2_slugs = (
            "In the sample the worry-about-difficulty item averages \\val{results.measurement_results.P1_ctt.items.0.mean}. "
            "The smallest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} "
            "for the helplessness item. "
            "In the present\nsample, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Overall, in this sample, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "In the focal\nsubgroup, the helplessness item shows the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "The largest Strongly agree share appears on the worry-about-poor-marks item "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "The smallest DIF effect occurs for the helplessness item at "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}."
        )
        assert len(released_facts._b70_conflicts(m2_slugs, res, {}, str(out_dir), ntex)) == 6
        m2_sl_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_slugs, results=res, output_dir=str(out_dir))
        assert "for the sample the worry-about-difficulty" not in m2_sl_rep
        assert "for the worry-about-difficulty item." in m2_sl_rep
        assert "In the present\nsample, item 6 draws" in m2_sl_rep
        assert "Overall, in this sample, item 6 draws" in m2_sl_rep
        assert "In the focal\nsubgroup, the worry-about-difficulty item shows" in m2_sl_rep
        assert "appears on item 6 (\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1})." in m2_sl_rep
        assert "occurs for the worry-about-difficulty item at \\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}." in m2_sl_rep
        assert released_facts.claim_number_conflict_findings(m2_sl_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_sl_rep, results=res, output_dir=str(out_dir))[0] == m2_sl_rep

        # R7-M3: shared modal/perfect across "and", hardly/rarely spared, & plural "Information functions"
        m3_grm = (
            "Test information will remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information has peaked near zero and exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Information functions across the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Tail information can hardly exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information has rarely exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert len(released_facts._b70_conflicts(m3_grm, res, {}, str(out_dir), ntex)) == 3
        m3_grm_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_grm, results=res, output_dir=str(out_dir))
        assert "Test information will remain smooth and be at least" in m3_grm_rep
        assert "Test information has peaked near zero and been at least" in m3_grm_rep
        assert "Information functions across the central band were at least" in m3_grm_rep
        assert "Tail information can hardly exceed" in m3_grm_rep
        assert "Tail information has rarely exceeded" in m3_grm_rep
        assert released_facts._b70_conflicts(m3_grm_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_grm_rep, results=res, output_dir=str(out_dir))[0] == m3_grm_rep

        # R7-M4: cross-category Strongly disagree / Disagree S_{k+1} & semicolon-independent clauses spared when two worry items are true top-2
        res_tw = copy.deepcopy(res)
        res_tw["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["1"] = 26.10
        res_tw["measurement_results"]["P1_ctt"]["items"][4]["response_distribution"]["1"] = 24.95
        res_tw["measurement_results"]["P1_ctt"]["items"][5]["response_distribution"]["1"] = 19.20
        res_tw["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["3"] = 45.50
        ntex_tw, _ = _render_ntex_and_vals(res_tw)
        (out_dir / "numbers.tex").write_text(ntex_tw, encoding="utf-8")
        for s_tw_ok in (
            "The two worry items show the strongest endorsement. At the opposite extreme, the helpless and nervous items draw the largest Strongly disagree shares at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.4} and "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.4}.",
            "The two worry items show the strongest Strongly agree endorsement. On Disagree, the helpless and worry-about-difficulty items lead at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3} and "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}.",
            "The two worry items show the strongest endorsement; on Disagree, the helpless and worry-about-difficulty items reach "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3} and "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}.",
            "The two worry items show the strongest Strongly agree endorsement, and on Disagree the helpless and worry-about-difficulty items reach "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3} and "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}.",
        ):
            assert released_facts.claim_number_conflict_findings(s_tw_ok, ntex_tw, [], res_tw, output_dir=str(out_dir)) == []
            assert prose_checks.repair_reader_prose_artifacts(s_tw_ok, results=res_tw, output_dir=str(out_dir))[0] == s_tw_ok
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R7-S1: "Unlike the metric step", active-past "constrained loadings", DIF range % comments, & predicative "analysis/parameters were locked"
        res_sc_neg = copy.deepcopy(res)
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 0.001
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.0003
        ntex_sn, _ = _render_ntex_and_vals(res_sc_neg)
        (out_dir / "numbers.tex").write_text(ntex_sn, encoding="utf-8")
        s1_unlike = (
            "\\subsection{Invariance}\n"
            "Metric and scalar steps yielded \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi} "
            "and \\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}. "
            "Unlike the metric step, at the scalar step both change statistics are negative."
        )
        assert released_facts._b70_conflicts(s1_unlike, res_sc_neg, {}, str(out_dir), ntex_sn) == []
        assert prose_checks.repair_reader_prose_artifacts(s1_unlike, results=res_sc_neg, output_dir=str(out_dir))[0] == s1_unlike
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        s1_act_inv = (
            "\\subsection{Invariance}\n"
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), "
            "both change statistics are negative, meaning that fit improved as the model constrained loadings across groups."
        )
        s1_act_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_act_inv, results=res, output_dir=str(out_dir))
        assert "and RMSEA decreased as the model constrained loadings across groups." in s1_act_rep
        assert released_facts._b70_conflicts(s1_act_rep, res, {}, str(out_dir), ntex) == []

        s1_dif_cmt = (
            "The DIF values range from % min item comment\n"
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2} to % max item comment\n"
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}."
        )
        s1_dc_rep, _ = prose_checks.repair_reader_prose_artifacts(s1_dif_cmt, results=res, output_dir=str(out_dir))
        assert "% min item comment\n\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2}" in s1_dc_rep
        assert "% max item comment\n\\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}." in s1_dc_rep
        assert released_facts._b70_conflicts(s1_dc_rep, res, {}, str(out_dir), ntex) == []

        s1_voc = "The analysis was locked, and the estimation parameters were locked."
        s1_voc_out, _ = prose_checks.repair_pipeline_vocabulary(s1_voc)
        assert prose_checks.pipeline_vocabulary_survivors(s1_voc_out, [s1_voc_out]) == []
        assert "The analysis was pre-specified, and the estimation parameters were pre-specified." == s1_voc_out


def test_b70_diff_review_r8_m1_m5(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R8-M1: parenthetical negative PPs spared, "Although ... not ..., in this sample," caught, & ", while ... does not, as expected," spared
        m1_true_neg = (
            "Moreover, in no subgroup, does the worry-about-poor-marks item draw the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Moreover, at no point, does tail information exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information, at no point, exceeds "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The worry-about-poor-marks item, in no subgroup, draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "The numeric model, under no specification, preserves the rank order of the two extreme items. "
            "Test information peaks near the mean, while tail information does not, as expected, exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The ordinal model converges cleanly, while we do not, given space limits, report the discrimination and threshold parameters across items. "
            "The anxious-about-failing item leads on Strongly agree "
            "(\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}), "
            "while we test whether, as expected, the worry-about-poor-marks item draws the largest Disagree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.3}). "
            "The largest Strongly agree share is not drawn by the worry-about-poor-marks item "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "The smallest DIF effect is not shown by the helplessness item "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2})."
        )
        assert released_facts.claim_number_conflict_findings(m1_true_neg, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_true_neg, results=res, output_dir=str(out_dir))[0] == m1_true_neg

        m1_false_pos = (
            "\\subsection{Invariance}\n"
            "At the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}, "
            "\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}), invariance held. "
            "Although strict invariance was not tested, however, both change statistics are negative.\n\n"
            "Although the ordinal model does not pass RMSEA, in this sample, the numeric model preserves the rank order of the two extreme items. "
            "When missingness is not listwise, however, the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Because sampling weights are not available, in practice, we report the discrimination and threshold parameters across items. "
            "Although extreme categories are not sparse, in this sample, the conditional standard error rises to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the low end of the trait continuum. "
            "While DIF is not statistically significant, however, the smallest DIF effect is "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}. "
            "The largest Strongly agree share, which is not surprising, is "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}. "
            "The smallest DIF effect, which is not flagged, is "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}."
        )
        assert len(released_facts._b70_conflicts(m1_false_pos, res, {}, str(out_dir), ntex)) == 8
        m1_fp_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_false_pos, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(m1_fp_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_fp_rep, results=res, output_dir=str(out_dir))[0] == m1_fp_rep

        # R8-M2: ", while/whereas" own_subj rebinding & passive "by the <slug> item"
        m2_tex = (
            "The anxious-about-failing item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}), "
            "while the worry-about-poor-marks item draws the largest Disagree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.3}). "
            "The largest DIF effect is \\val{results.measurement_results.P5_dif.GRP_SEX.items.5.delta_pseudo_r2}, "
            "while the helplessness item shows the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "The largest Strongly agree share is drawn by the worry-about-poor-marks item "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "The smallest DIF effect is shown by the helplessness item "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2})."
        )
        assert len(released_facts._b70_conflicts(m2_tex, res, {}, str(out_dir), ntex)) == 4
        m2_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_tex, results=res, output_dir=str(out_dir))
        assert "(for item 4))" not in m2_rep
        assert "while the helplessness item draws the largest Disagree share (\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3})." in m2_rep
        assert "while item 1 shows the smallest DIF effect (\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2})." in m2_rep
        assert "drawn by the anxious-about-failing item (\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1})." in m2_rep
        assert "shown by item 1 (\\val{results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2})." in m2_rep
        assert released_facts.claim_number_conflict_findings(m2_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_rep, results=res, output_dir=str(out_dir))[0] == m2_rep

        m2_ctt_only = (
            "The anxious-about-failing item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}), "
            "while the worry-about-poor-marks item draws the largest Disagree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.3})."
        )
        m2_co_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_ctt_only, results=res, output_dir=str(out_dir))
        assert "while item 4 draws the largest Disagree share (\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3})." in m2_co_rep
        assert released_facts.claim_number_conflict_findings(m2_co_rep, ntex, [], res, output_dir=str(out_dir)) == []

        # R8-M3: 2-clause invariance step scoping + < 250ms 25KB ReDoS bounds
        res_sc_neg = copy.deepcopy(res)
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 0.001
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.0003
        ntex_sn, _ = _render_ntex_and_vals(res_sc_neg)
        (out_dir / "numbers.tex").write_text(ntex_sn, encoding="utf-8")
        m3_two_cl = (
            "\\subsection{Invariance}\n"
            "At the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), "
            "CFI rises slightly, whereas at the scalar step both change statistics are negative. "
            "Although the metric step shows a positive CFI change, at the scalar step both change statistics are negative."
        )
        assert released_facts._b70_conflicts(m3_two_cl, res_sc_neg, {}, str(out_dir), ntex_sn) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_two_cl, results=res_sc_neg, output_dir=str(out_dir))[0] == m3_two_cl
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        for big_case in (
            "\\subsection{Invariance}\nBoth step changes are negative, meaning that fit improved, " + ("as metric constraints " * 1100) + ".",
            "\\subsection{Invariance}\n" + ("Both step changes are negative, meaning that fit improved as metric constraints " * 320) + "x",
            ("the two worry items " * 1200)
            + "show the strongest endorsement at "
            + "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            + "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}.",
        ):
            t0 = time.perf_counter()
            prose_checks.repair_reader_prose_artifacts(big_case, results=res, output_dir=str(out_dir))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert dt_ms < 250.0, f"ReDoS regression: {dt_ms:.1f} ms"

        # R8-M4: prepositional "to", compound subjects, & subordinate "Although ... has/can"
        m4_grm = (
            "Information values span from -1 to 1 and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Information curves rise close to the peak and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information and precision peak near zero and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although one item has shown skew, test information peaked near zero and exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although extreme responses can be sparse, information values remain high and exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information tends to peak near zero and exceed \\val{results.measurement_results.P4_grm.min_info}."
        )
        m4_rep, _ = prose_checks.repair_reader_prose_artifacts(m4_grm, results=res, output_dir=str(out_dir))
        assert "span from -1 to 1 and are at least" in m4_rep
        assert "rise close to the peak and are at least" in m4_rep
        assert "Test information and precision peak near zero and are at least" in m4_rep
        assert "test information peaked near zero and was at least" in m4_rep
        assert "information values remain high and are at least" in m4_rep
        assert "Test information tends to peak near zero and be at least" in m4_rep
        assert released_facts._b70_conflicts(m4_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m4_rep, results=res, output_dir=str(out_dir))[0] == m4_rep

        # R8-M5 & R8-C1: "highest agreement" + overlapping Disagree top-2, ", and in the Agree category...", & predicative "locked"
        res_tw = copy.deepcopy(res)
        res_tw["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["1"] = 26.10
        res_tw["measurement_results"]["P1_ctt"]["items"][4]["response_distribution"]["1"] = 24.95
        res_tw["measurement_results"]["P1_ctt"]["items"][5]["response_distribution"]["1"] = 19.20
        res_tw["measurement_results"]["P1_ctt"]["items"][0]["response_distribution"]["3"] = 45.50
        res_tw["measurement_results"]["P1_ctt"]["items"][2]["response_distribution"]["2"] = 39.20
        res_tw["measurement_results"]["P1_ctt"]["items"][3]["response_distribution"]["2"] = 38.80
        ntex_tw, _ = _render_ntex_and_vals(res_tw)
        (out_dir / "numbers.tex").write_text(ntex_tw, encoding="utf-8")
        for s_m5_ok in (
            "The two worry items draw the highest agreement. On Disagree, the helpless and worry-about-difficulty items lead at "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3} and "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}.",
            "The two worry items draw the highest agreement. Across the scale, "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.3} and "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3} lead.",
            "The two worry items show the strongest endorsement, and in the Agree category the nervous and helpless items reach "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.2} and "
            "\\val{results.measurement_results.P1_ctt.items.3.response_distribution.2}.",
        ):
            assert released_facts.claim_number_conflict_findings(s_m5_ok, ntex_tw, [], res_tw, output_dir=str(out_dir)) == []
            assert prose_checks.repair_reader_prose_artifacts(s_m5_ok, results=res_tw, output_dir=str(out_dir))[0] == s_m5_ok
            assert prose_checks.b70_descriptor_issues(s_m5_ok, res_tw) == []
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        c1_voc = "The factor loadings were locked across groups, and the model in this study was locked."
        c1_voc_out, _ = prose_checks.repair_pipeline_vocabulary(c1_voc)
        assert prose_checks.pipeline_vocabulary_survivors(c1_voc_out, [c1_voc_out]) == []
        assert "The factor loadings were pre-specified across groups, and the model in this study was pre-specified." == c1_voc_out


def test_b70_diff_review_r9_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R9-M1: "None of ..." / ", in none of ...," / "fails/unable to exceed" spared;
        # mid-subordinate "Although ... does not, in this sample, vanish, <main>" caught.
        m1_spared = (
            "None of the worry items draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "None of the tail points exceeds "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information, in none of the tails, exceeds "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "None of the worry items shows the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "In the numeric sensitivity check, none of the alternative specifications preserves the rank order of the two extreme items. "
            "Tail information fails to exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information is unable to exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while tail information fails, in practice, to exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while tail information is unable, in practice, to exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        m1_caught = (
            "Although tail information does not, in this sample, vanish, test information exceeds "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although the ordinal model fails, test information exceeds "
            "\\val{results.measurement_results.P4_grm.min_info}. "
            "With none of the convergence warnings, the numeric model preserves the rank order of the two extreme items."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 3
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        # R9-M2: comparator/causal \val{...steps.1...} step scoping + "when constrained <noun> equalize" tense
        m2_r123_fn = (
            "\\subsection{Invariance}\n"
            "Unlike the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), "
            "at the scalar step both change statistics are negative."
        )
        assert len(released_facts._b70_conflicts(m2_r123_fn, res, {}, str(out_dir), ntex)) == 1
        m2_fn_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_r123_fn, results=res, output_dir=str(out_dir))
        assert released_facts._b70_conflicts(m2_fn_rep, res, {}, str(out_dir), ntex) == []

        res_sc_neg = copy.deepcopy(res)
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 0.001
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.0003
        ntex_sn, _ = _render_ntex_and_vals(res_sc_neg)
        (out_dir / "numbers.tex").write_text(ntex_sn, encoding="utf-8")
        for s_cmp_ok in (
            "\\subsection{Invariance}\nUnlike the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), at the scalar step both change statistics are negative.",
            "\\subsection{Invariance}\nCompared with the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), at the scalar step both change statistics are negative.",
            "\\subsection{Invariance}\nAt the scalar step, unlike the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), both change statistics are negative.",
            "\\subsection{Invariance}\nBecause at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) CFI rises slightly, at the scalar step both change statistics are negative.",
            "\\subsection{Invariance}\nWhen scalar intercepts are constrained (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), both change statistics are negative.",
        ):
            assert released_facts._b70_conflicts(s_cmp_ok, res_sc_neg, {}, str(out_dir), ntex_sn) == []
            assert prose_checks.repair_reader_prose_artifacts(s_cmp_ok, results=res_sc_neg, output_dir=str(out_dir))[0] == s_cmp_ok
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        m2_tense = (
            "\\subsection{Invariance}\n"
            "Across the invariance ladder, we evaluate CFI and RMSEA. "
            "Both step changes are negative, meaning that fit improved when constrained loadings equalize item slopes."
        )
        m2_t_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_tense, results=res, output_dir=str(out_dir))
        assert "and RMSEA decreases when constrained loadings equalize item slopes." in m2_t_rep
        assert released_facts._b70_conflicts(m2_t_rep, res, {}, str(out_dir), ntex) == []

        # R9-M3: relative-clause coordination & compound past-tense subjects in B70-3b
        m3_rel = (
            "The model yields a curve that will peak near zero and exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "The scale has a central band which can stay flat and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The model yields a curve that has peaked near zero and exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "Values on a scale whose items can cluster remain smooth and exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information and precision peaked near zero and exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Both the wider band and the narrower band exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}."
        )
        m3_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_rel, results=res, output_dir=str(out_dir))
        assert "a curve that will peak near zero and be at least" in m3_rep
        assert "a central band which can stay flat and be at least" in m3_rep
        assert "a curve that has peaked near zero and been at least" in m3_rep
        assert "Values on a scale whose items can cluster remain smooth and are at least" in m3_rep
        assert "Test information and precision peaked near zero and were at least" in m3_rep
        assert "Both the wider band and the narrower band were at least" in m3_rep
        assert released_facts._b70_conflicts(m3_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_rep, results=res, output_dir=str(out_dir))[0] == m3_rep


def test_b70_diff_review_r10_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R10-M1: participial ", with no/none of <NP> <V-ing>", separated infinitival negation, & "while ... does not in the tails, in practice, exceed"
        m1_spared = (
            "Strongly agree peaks on the final item, with none of the worry items drawing the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "For the anxious-about-failing item, Strongly agree is \\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}, "
            "with none of the worry items drawing the largest Strongly agree share. "
            "The DIF values are small, with none of the worry items showing the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "Test information drops at the extremes, with no tail point staying above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information drops at the extremes, with none of the tail points staying above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Endorsement is spread across the scale, with none of the respondents giving the strongest endorsement on the two worry items. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "Tail information fails ever to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information fails in the tails to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Tail information is unable at the extremes to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "At the upper boundary, test information is too low to exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "Test information peaks near zero, while tail information does not in the tails, in practice, exceed "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        m1_with_false_main = (
            "For the worry-about-poor-marks item, Strongly agree is \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}, "
            "with none of the worry items drawing the largest Strongly agree share."
        )
        assert released_facts.claim_number_conflict_findings(m1_with_false_main, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_with_false_main, results=res, output_dir=str(out_dir))[0] == m1_with_false_main

        # R10-M2: trailing "[,] because/since", "Moreover, because ..., ", cross-ladder "Unlike the numeric sensitivity ladder", & reduced participles
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")
        for m2_fn in (
            "\\subsection{Invariance}\nAt the scalar step both change statistics are negative, because at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) loadings were already equated.",
            "\\subsection{Invariance}\nUnlike the numeric sensitivity ladder (\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi}), on the ordinal ladder at the scalar step both change statistics are negative.",
        ):
            assert len(released_facts._b70_conflicts(m2_fn, res_num, {}, str(out_dir), ntex_num)) == 1
            m2_fn_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_fn, results=res_num, output_dir=str(out_dir))
            assert released_facts._b70_conflicts(m2_fn_rep, res_num, {}, str(out_dir), ntex_num) == []

        res_sc_neg = copy.deepcopy(res)
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][1]["delta_cfi"] = 0.001
        res_sc_neg["measurement_results"]["P6_invariance"]["GRP_SEX"]["steps"][2]["delta_cfi"] = -0.0003
        ntex_sn, _ = _render_ntex_and_vals(res_sc_neg)
        (out_dir / "numbers.tex").write_text(ntex_sn, encoding="utf-8")
        for s_ok_r10 in (
            "\\subsection{Invariance}\nAt the scalar step both change statistics are negative because at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) CFI rises slightly.",
            "\\subsection{Invariance}\nMoreover, because at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) CFI rises slightly, at the scalar step both change statistics are negative.",
        ):
            assert released_facts._b70_conflicts(s_ok_r10, res_sc_neg, {}, str(out_dir), ntex_sn) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_r10, results=res_sc_neg, output_dir=str(out_dir))[0] == s_ok_r10
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        m2_part_tense = (
            "\\subsection{Invariance}\nAcross the invariance ladder, we evaluate CFI and RMSEA. "
            "Both step changes are negative, meaning that fit improved when item loadings constrained across groups equalize slopes. "
            "Both step changes are negative, meaning that fit improved when newly constrained loadings govern item slopes."
        )
        m2_pt_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_part_tense, results=res, output_dir=str(out_dir))
        assert "and RMSEA decreases when item loadings constrained across groups equalize slopes." in m2_pt_rep
        assert "and RMSEA decreases when newly constrained loadings govern item slopes." in m2_pt_rep
        assert released_facts._b70_conflicts(m2_pt_rep, res, {}, str(out_dir), ntex) == []

        # R10-M3: complementizer "<verb> that", antecedent "of"/"for" PPs, & regular past verbs before compound objects
        m3_r10 = (
            "The plot shows that values that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "The model yields a curve of information values that peaked near zero and exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "The model yields curves of test information that peaked near zero and exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "The plot displays estimates for the central band that exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The curve covered both the center and the tail and exceeded \\val{results.measurement_results.P4_grm.min_info}."
        )
        m3_r10_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_r10, results=res, output_dir=str(out_dir))
        assert "values that can vary across items remain smooth and are at least" in m3_r10_rep
        assert "a curve of information values that peaked near zero and was at least" in m3_r10_rep
        assert "curves of test information that peaked near zero and were at least" in m3_r10_rep
        assert "estimates for the central band that were at least" in m3_r10_rep
        assert "The curve covered both the center and the tail and was at least" in m3_r10_rep
        assert released_facts._b70_conflicts(m3_r10_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_r10_rep, results=res, output_dir=str(out_dir))[0] == m3_r10_rep


def test_b70_diff_review_r11_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R11-M1: mid-participial asides, non-alpha <NP> tokens, nominal -ing words, incomplete heads before asides, & "too <adj> ... [to]"
        m1_spared = (
            "Strongly agree peaks on the final item, with none of the worry items, in this sample, drawing the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Test information peaks in the center, with no grid point beyond 2 SD staying above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, with none of the model's tail points staying above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, with no $\\theta$ point in the tails staying above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The DIF values are small, with none of the scale's worry items showing the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "The DIF values are small, with no \\emph{worry} item showing the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2}). "
            "Endorsement is spread across the scale, with none of the sample's respondents giving the strongest endorsement on the two worry items. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "Strongly agree peaks on the final item, while no worry item draws, in this sample, the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Test information peaks near zero, while tail information has hardly, in practice, exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no tail point has, in practice, exceeded "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "At the upper boundary, test information is too low in the upper tail to exceed "
            "\\val{results.measurement_results.P4_grm.min_info}. "
            "At the upper boundary, test information falls too low to exceed "
            "\\val{results.measurement_results.P4_grm.min_info}."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        m1_caught = (
            "Test information with no ceiling effect stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information estimated with no smoothing exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "With no weighting the worry-about-poor-marks item draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Although the ordinal model fails, the largest Strongly agree share is "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}.\n\n"
            "\\subsection{Numeric CFA}\n"
            "With no missing values the numeric model preserves the rank order of the two extreme items."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 5
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        # R11-M2: cross-ladder ", whereas" per-clause scoping, 2-word "metric invariance step", & "were ... under <NP>" past tense
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for m2_fn in (
            "\\subsection{Invariance}\nOn the ordinal ladder at the scalar step both change statistics are negative, whereas on the numeric sensitivity ladder (\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi}) loadings are continuous.",
            "\\subsection{Invariance}\nUnlike the metric invariance step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), at the scalar step both change statistics are negative.",
        ):
            assert len(released_facts._b70_conflicts(m2_fn, res_num, {}, str(out_dir), ntex_num)) == 1
            m2_fn_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_fn, results=res_num, output_dir=str(out_dir))
            assert released_facts._b70_conflicts(m2_fn_rep, res_num, {}, str(out_dir), ntex_num) == []

        m2_fp = (
            "\\subsection{Invariance}\n"
            "On the numeric sensitivity ladder at the scalar step both change statistics are negative, "
            "whereas on the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward."
        )
        assert released_facts._b70_conflicts(m2_fp, res_num, {}, str(out_dir), ntex_num) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_fp, results=res_num, output_dir=str(out_dir))[0] == m2_fp

        m2_both_cl = (
            "\\subsection{Invariance}\n"
            "On the numeric sensitivity ladder at the scalar step both change statistics are negative, "
            "whereas on the ordinal ladder at the scalar step both change statistics are negative."
        )
        assert len(released_facts._b70_conflicts(m2_both_cl, res_num, {}, str(out_dir), ntex_num)) == 1
        m2_bc_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_both_cl, results=res_num, output_dir=str(out_dir))
        assert "On the numeric sensitivity ladder at the scalar step both change statistics are negative," in m2_bc_rep
        assert "whereas on the ordinal ladder at the scalar step both change statistics remain well within" in m2_bc_rep
        assert released_facts._b70_conflicts(m2_bc_rep, res_num, {}, str(out_dir), ntex_num) == []
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        m2_were = (
            "\\subsection{Invariance}\n"
            "Across the invariance ladder, we evaluated CFI and RMSEA. "
            "At the scalar step, fit held and both step changes were negative, meaning that fit improved under scalar constraints."
        )
        m2_w_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_were, results=res, output_dir=str(out_dir))
        assert "both step changes remained well within the invariance thresholds, and RMSEA decreased under scalar constraints." in m2_w_rep
        assert released_facts._b70_conflicts(m2_w_rep, res, {}, str(out_dir), ntex) == []

        # R11-M3: copular/adverbial complementizer "that", coordinated object adjectives, & restrictive "where"
        m3_r11 = (
            "The key finding is that values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The plot shows clearly that values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The plot shows clearly that values that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.min_info}. "
            "The model yields a smooth and unimodal curve that peaked near zero and exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "The calibration produces high and stable test information that peaked near zero and exceeded \\val{results.measurement_results.P4_grm.min_info}. "
            "Values in the region where the curve peaks exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The plot shows a region where values exceeded \\val{results.measurement_results.P4_grm.min_info}."
        )
        m3_r11_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_r11, results=res, output_dir=str(out_dir))
        assert "finding is that values in the central band were at least" in m3_r11_rep
        assert "shows clearly that values in the central band were at least" in m3_r11_rep
        assert "shows clearly that values that can vary across items remain smooth and are at least" in m3_r11_rep
        assert "a smooth and unimodal curve that peaked near zero and was at least" in m3_r11_rep
        assert "high and stable test information that peaked near zero and was at least" in m3_r11_rep
        assert "Values in the region where the curve peaks were at least" in m3_r11_rep
        assert "shows a region where values were at least" in m3_r11_rep
        assert released_facts._b70_conflicts(m3_r11_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_r11_rep, results=res, output_dir=str(out_dir))[0] == m3_r11_rep


def test_b70_diff_review_r12_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R12-M1: closed ", with no <NP>," parentheticals & VP-ellipsis Although openers caught;
        # "With none of these <V-ing>", verbless object rest_probe, & past-tense "reached" spared.
        m1_caught = (
            "Test information, with no ceiling effect, stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information, with no smoothing, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information, with no outlying points, stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "We, with no item pruning, report the discrimination and threshold parameters across items. "
            "The worry-about-poor-marks item, with no remaining flags, draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Although the trait distribution is not skewed as a clinical scale typically is, test information stays above "
            "\\val{results.measurement_results.P4_grm.central_band_1sd_min_info}.\n\n"
            "\\subsection{Numeric CFA}\n"
            "The numeric model, with no missing values, preserves the rank order of the two extreme items. "
            "Although the ordinal model does not fail as a misspecified model would, the numeric model preserves the rank order of the two extreme items."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 8
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        m1_spared = (
            "With none of these giving the strongest endorsement on the two worry items, endorsement concentrates at the end. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "While no subgroup shows, in this sample, the strongest endorsement on the two worry items, endorsement concentrates at the end. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "Strongly agree peaked on the final item, while no worry item reached, in this sample, the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "DIF peaked on the final item, while no worry item reached, in this sample, the smallest DIF effect "
            "(\\val{results.measurement_results.P5_dif.GRP_SEX.items.3.delta_pseudo_r2})."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        # R12-M2: leading While/Because/When cross-ladder & cross-step isolation + "; ... primary model"
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_m2 in (
            "\\subsection{Invariance}\nWhile on the numeric sensitivity ladder at the scalar step both change statistics are negative, on the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nWhile at the metric step both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nWhen the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) holds, on the numeric sensitivity ladder at the scalar step both change statistics are negative.",
        ):
            assert released_facts._b70_conflicts(s_ok_m2, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_m2, results=res_num, output_dir=str(out_dir))[0] == s_ok_m2

        for s_fn_m2 in (
            "\\subsection{Invariance}\nWhile on the ordinal ladder at the scalar step both change statistics are negative, on the numeric sensitivity ladder (\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi}) both deltas fall below zero.",
            "\\subsection{Invariance}\nBecause on the numeric sensitivity ladder (\\val{results.measurement_results.P6_invariance_numeric_sensitivity.GRP_SEX.steps.2.delta_cfi}) loadings are continuous, on the ordinal ladder at the scalar step both change statistics are negative.",
            "\\subsection{Invariance}\nWe first fit the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}). On the numeric sensitivity ladder at the scalar step both change statistics are negative; at the scalar step on the primary model both change statistics are negative.",
        ):
            assert len(released_facts._b70_conflicts(s_fn_m2, res_num, {}, str(out_dir), ntex_num)) == 1
            s_fn_rep, _ = prose_checks.repair_reader_prose_artifacts(s_fn_m2, results=res_num, output_dir=str(out_dir))
            assert released_facts._b70_conflicts(s_fn_rep, res_num, {}, str(out_dir), ntex_num) == []
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R12-M3: participial/plural-copular/conjunctive "that", after_w "where" selection, 4-word rel_lead_vp_re, & multi-and compound subjects
        m3_r12 = (
            "The test information curve peaks near the center, indicating that values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The item slopes are steep, confirming that values that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The six items yield high values near zero, indicating that test information in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The item slopes are steep, such that values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The main findings are that values in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Figure 2 highlights the region where values exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Table 4 summarizes the trait regions where test information exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that the model generates in the region where the curve peaks exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values in the region where the item information curves can vary remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "High and stable test information and conditional precision exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m3_r12_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_r12, results=res, output_dir=str(out_dir))
        assert "indicating that values in the central band were at least" in m3_r12_rep
        assert "confirming that values that can vary across items remain smooth and are at least" in m3_r12_rep
        assert "indicating that test information in the central band was at least" in m3_r12_rep
        assert "such that values in the central band were at least" in m3_r12_rep
        assert "findings are that values in the central band were at least" in m3_r12_rep
        assert "highlights the region where values were at least" in m3_r12_rep
        assert "summarizes the trait regions where test information was at least" in m3_r12_rep
        assert "Values that the model generates in the region where the curve peaks were at least" in m3_r12_rep
        assert "where the item information curves can vary remain smooth and are at least" in m3_r12_rep
        assert "High and stable test information and conditional precision were at least" in m3_r12_rep
        assert released_facts._b70_conflicts(m3_r12_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m3_r12_rep, results=res, output_dir=str(out_dir))[0] == m3_r12_rep


def test_b70_diff_review_r13_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R13-M1: complete subordinate heads before main-clause intro PPs, postnominal vs prenominal "remaining",
        # and closed ", with no remaining <noun>," in _B70_PAREN_ASIDE_RE.
        m1_caught = (
            "Although no item misfits, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although no item fails in the tails, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Because no item drops out, in this sample, we report the discrimination and threshold parameters across items. "
            "Values on a scale that, with no remaining flags, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}.\n\n"
            "\\subsection{Numeric CFA}\n"
            "While no loading collapses, in this sample, the numeric model preserves the rank order of the two extreme items. "
            "Although the ordinal model does not fail as a misspecified model would, in this sample, the numeric model preserves the rank order of the two extreme items."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 6
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert "remain smooth and are at least" in m1_c_rep
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        m1_spared = (
            "With no subgroup remaining where the two worry items show the strongest endorsement, endorsement concentrates at the end. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "Strongly agree peaked on the final item, while no retained item, in this sample, draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1})."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        # R13-M2: masked clause splitting across \val{...} and $[-1.25, 1.25]$ in B70-3b/3d,
        # plus where_fin_v_re attributive -ed & embedded relative-clause subject resolution.
        m2_spared = (
            "No point in $[-3.0, -2.0]$ stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "No tail region reaches \\val{results.measurement_results.P4_grm.max_info} and stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "We test whether test information peaks at \\val{results.measurement_results.P4_grm.max_info} and exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, with no tail point staying strictly above \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info} and above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "No table for the \\val{results.measurement_results.P4_grm.n_items} items lists the discrimination and threshold parameters across items."
        )
        assert released_facts.claim_number_conflict_findings(m2_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_spared, results=res, output_dir=str(out_dir))[0] == m2_spared

        m2_caught = (
            "Values across $[-1.25, 1.25]$ exceeded \\val{results.measurement_results.P4_grm.central_band_1p25sd_min_info}. "
            "Values peaked at \\val{results.measurement_results.P4_grm.max_info} near zero and exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information can peak at \\val{results.measurement_results.P4_grm.max_info} and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information has peaked at \\val{results.measurement_results.P4_grm.max_info} and exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Figure 2 highlights the region where all estimated values exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Figure 2 highlights the region where values across plotted bands exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Table 4 summarizes the regions where conditional precision in pooled analyses exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Figure 2 highlights the region where values that peak near zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Figure 2 highlights the regions where test information that peaks near zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that the model generates in the region where the curve can peak remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that were generated in the region where the curve peaks exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The plot that we constructed shows a curve that can peak near zero and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m2_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_caught, results=res, output_dir=str(out_dir))
        assert "Values across $[-1.25, 1.25]$ were at least" in m2_c_rep
        assert "Values peaked at \\val{results.measurement_results.P4_grm.max_info} near zero and were at least" in m2_c_rep
        assert "Test information can peak at \\val{results.measurement_results.P4_grm.max_info} and be at least" in m2_c_rep
        assert "Test information has peaked at \\val{results.measurement_results.P4_grm.max_info} and been at least" in m2_c_rep
        assert "where all estimated values were at least" in m2_c_rep
        assert "where values across plotted bands were at least" in m2_c_rep
        assert "where conditional precision in pooled analyses was at least" in m2_c_rep
        assert "where values that peak near zero were at least" in m2_c_rep
        assert "where test information that peaks near zero was at least" in m2_c_rep
        assert "where the curve can peak remain smooth and are at least" in m2_c_rep
        assert "Values that were generated in the region where the curve peaks were at least" in m2_c_rep
        assert "shows a curve that can peak near zero and be at least" in m2_c_rep
        assert released_facts._b70_conflicts(m2_c_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_c_rep, results=res, output_dir=str(out_dir))[0] == m2_c_rep

        # R13-M3: B70-4c trailing although/because trimming before causal_sub_re + \val{...} inside Pattern A as_cl
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_m3 in (
            "\\subsection{Invariance}\nWhen metric constraints are imposed, both change statistics are negative although at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nWhen metric constraints are imposed, both change statistics are negative, because only at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) does CFI edge upward.",
            "\\subsection{Invariance}\nSince on the numeric sensitivity ladder loadings are linear, both change statistics are negative although on the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
        ):
            assert released_facts._b70_conflicts(s_ok_m3, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_m3, results=res_num, output_dir=str(out_dir))[0] == s_ok_m3

        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
        m3_pat_a = (
            "\\subsection{Invariance}\n"
            "Both change statistics are negative, meaning that fit improved when scalar constraints "
            "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}) were added."
        )
        m3_pa_rep, _ = prose_checks.repair_reader_prose_artifacts(m3_pat_a, results=res, output_dir=str(out_dir))
        assert "and RMSEA decreased when scalar constraints (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_rmsea}) were added." in m3_pa_rep
        assert released_facts._b70_conflicts(m3_pa_rep, res, {}, str(out_dir), ntex) == []


def test_b70_diff_review_r14_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R14-M1: general subordinate-head finite-verb vs "no <adj> <pl-noun>" homograph detection,
        # "none of them/these remaining <adj>" preservation, & >2-word ", with no remaining <NP>," asides.
        m1_caught = (
            "Although no loading attenuates, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although no threshold reverses, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although no residual correlates strongly, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although none of the loadings attenuate, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Although no items cross-load, in this sample, test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values on a scale that, with no remaining flags in this sample, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values on a scale that, with no remaining DIF or misfit flags, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 7
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert m1_c_rep.count("remain smooth and are at least") == 2
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        m1_spared = (
            "Test information peaks near zero, while no extreme ranges, in this sample, exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "With none of them remaining problematic where the two worry items show the strongest endorsement, endorsement concentrates at the end. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale. "
            "With none of these remaining elevated where the two worry items show the strongest endorsement, endorsement concentrates at the end. "
            "Specifically, \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1} top the scale."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        # R14-M2: sub_rel_strip_re superset of pre_rel_verb_re + where_fin_v_re finite -ed predicates
        m2_r14 = (
            "Values that maintain high precision in the region where the curve peaks near zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that maintain high precision in the region where the curve can peak remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that the table presents in the region where the curve can peak remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information in the region where items discriminated best exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information in the region where all items converged cleanly exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values in the region where conditional precision concentrated near zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m2_r14_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_r14, results=res, output_dir=str(out_dir))
        assert "where the curve peaks near zero were at least" in m2_r14_rep
        assert m2_r14_rep.count("where the curve can peak remain smooth and are at least") == 2
        assert "where items discriminated best was at least" in m2_r14_rep
        assert "where all items converged cleanly was at least" in m2_r14_rep
        assert "where conditional precision concentrated near zero were at least" in m2_r14_rep
        assert released_facts._b70_conflicts(m2_r14_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_r14_rep, results=res, output_dir=str(out_dir))[0] == m2_r14_rep

        # R14-M3: B70-4c contrast_sub_re / causal_sub_re finite-verb check preserving comma-delimited intro step/ladder PPs
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_r14 in (
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward, whereas at the metric step, both change statistics are negative.",
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward on the ordinal ladder, whereas on the numeric sensitivity ladder, both change statistics are negative.",
            "\\subsection{Invariance}\nCFI edges upward at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), while at the metric step, both change statistics are negative.",
            "\\subsection{Invariance}\nCFI edges upward at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), although on the numeric sensitivity ladder, both change statistics are negative.",
            "\\subsection{Invariance}\nWhen at the metric step, both change statistics are negative, scalar constraints (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) edge CFI upward.",
            "\\subsection{Invariance}\nAlthough at the metric step, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAlthough on the numeric sensitivity ladder, at the scalar step, both change statistics are negative, on the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
        ):
            assert released_facts._b70_conflicts(s_ok_r14, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_r14, results=res_num, output_dir=str(out_dir))[0] == s_ok_r14

        s_fn_r14 = (
            "\\subsection{Invariance}\n"
            "Although at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), both change statistics are negative, "
            "at the scalar step, both change statistics are negative."
        )
        assert len(released_facts._b70_conflicts(s_fn_r14, res_num, {}, str(out_dir), ntex_num)) == 1
        s_fn_r14_rep, _ = prose_checks.repair_reader_prose_artifacts(s_fn_r14, results=res_num, output_dir=str(out_dir))
        assert "Although at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}), both change statistics are negative," in s_fn_r14_rep
        assert "at the scalar step, both change statistics remain well within" in s_fn_r14_rep
        assert released_facts._b70_conflicts(s_fn_r14_rep, res_num, {}, str(out_dir), ntex_num) == []


def test_b70_diff_review_r15_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R15-M1: "with no remaining <adj> <noun>" caught; "while no <NP + PP/passive>, in this sample, <V>" spared.
        m1_caught = (
            "With no remaining problematic items test information stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information with no remaining significant flags stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values on a scale that, with no remaining significant flags, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values on a scale that, with no remaining problematic items, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values on a scale that, with no remaining large residuals, can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information, with no remaining extreme values, stays above \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert len(released_facts._b70_conflicts(m1_caught, res, {}, str(out_dir), ntex)) == 6
        m1_c_rep, _ = prose_checks.repair_reader_prose_artifacts(m1_caught, results=res, output_dir=str(out_dir))
        assert m1_c_rep.count("remain smooth and are at least") == 3
        assert released_facts.claim_number_conflict_findings(m1_c_rep, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_c_rep, results=res, output_dir=str(out_dir))[0] == m1_c_rep

        m1_spared = (
            "Test information peaks near zero, while no points outside the central band, in this sample, exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no point estimated in the tails, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no points throughout the tails, in this sample, exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Strongly agree peaked on the final item, while no item retained after screening, in this sample, draws the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1})."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        # R15-M2: numbered subjects in sub_rel_strip_re, report(s) in pre_rel_verb_re, & adverbial/passive -ed in where_fin_v_re
        m2_r15 = (
            "Values that Table 4 presents in the region where the curve can peak remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that Figure 2 plots in the region where the curve peaks near zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values that Model 2 generates in the region where the curve can peak remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Both models report a minimum that exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information in the region where items closely tracked the latent trait exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values in the region where test information closely mirrored the ordinal curve exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Regions where test information estimated in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} lie near zero. "
            "Table 4 reports the regions where test information estimated in the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m2_r15_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_r15, results=res, output_dir=str(out_dir))
        assert m2_r15_rep.count("where the curve can peak remain smooth and are at least") == 2
        assert "Values that Figure 2 plots in the region where the curve peaks near zero were at least" in m2_r15_rep
        assert "Both models report a minimum that was at least" in m2_r15_rep
        assert "where items closely tracked the latent trait was at least" in m2_r15_rep
        assert "where test information closely mirrored the ordinal curve were at least" in m2_r15_rep
        assert "Regions where test information estimated in the central band was at least" in m2_r15_rep
        assert "Table 4 reports the regions where test information estimated in the central band was at least" in m2_r15_rep
        assert released_facts._b70_conflicts(m2_r15_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_r15_rep, results=res, output_dir=str(out_dir))[0] == m2_r15_rep

        # R15-M3: B70-4c parenthetical/passive/"our" intro PPs, trailing ", whereas ..., so ...", & motion verbs in inv_sub_fin_v_re
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_r15 in (
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward, whereas at the metric step (which tests equal loadings), both change statistics are negative.",
            "\\subsection{Invariance}\nAlthough at the metric step (which tests equal loadings), both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward, whereas under metric constraints imposed across groups, both change statistics are negative.",
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward, whereas in our constrained metric model, both change statistics are negative.",
            "\\subsection{Invariance}\nWhile at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI ticks upward, at the metric step both change statistics are negative.",
            "\\subsection{Invariance}\nWhile at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI shifts upward slightly, at the metric step both change statistics are negative.",
            "\\subsection{Invariance}\nCFI edges upward on the ordinal ladder (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), whereas on the numeric sensitivity ladder, loadings are linear, so both change statistics are negative.",
        ):
            assert released_facts._b70_conflicts(s_ok_r15, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_r15, results=res_num, output_dir=str(out_dir))[0] == s_ok_r15

        for s_fn_r15 in (
            "\\subsection{Invariance}\nWhile at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) CFI drops slightly, at the scalar step both change statistics are negative.",
            "\\subsection{Invariance}\nWhile at the metric step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) fit shifts slightly, at the scalar step both change statistics are negative.",
        ):
            assert len(released_facts._b70_conflicts(s_fn_r15, res_num, {}, str(out_dir), ntex_num)) == 1
            s_fn_r15_rep, _ = prose_checks.repair_reader_prose_artifacts(s_fn_r15, results=res_num, output_dir=str(out_dir))
            assert released_facts._b70_conflicts(s_fn_r15_rep, res_num, {}, str(out_dir), ntex_num) == []


def test_b70_diff_review_r16_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R16-M1: passive "<participle> to/as" modifiers & post-comma participial "remaining high enough" spared.
        m1_spared = (
            "Test information peaks near zero, while no parameter fixed to zero, in this model, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Strongly agree peaked on the final item, while no item constrained to equality, in this sample, attains the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Strongly agree peaked on the final item, while no item flagged as misfitting, in this sample, exhibits the largest Strongly agree share "
            "(\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}). "
            "Conditional standard error stays low near zero, while no point anchored to the lower grid end, in this model, rises to "
            "\\val{results.measurement_results.P4_grm.conditional_se_max} at the lower end of the trait continuum. "
            "Test information peaks near zero, with no point, in this sample, remaining high enough to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, with no point, in this sample, remaining sufficient to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, with none of these, in this sample, remaining high enough to exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no point that the grid includes, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert released_facts.claim_number_conflict_findings(m1_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_spared, results=res, output_dir=str(out_dir))[0] == m1_spared

        # R16-M2: attributive/passive -ed & objectless homographs in pre_rel_verb_re, subjectless "that <VP>" in comp_that_re, & "<participle> to" in where_fin_v_re
        m2_r16 = (
            "The estimated values in the central band that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Estimated values that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values reported in Table 4 that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values estimated in the central band that covers zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values reported in Table 4 that span the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values computed across the central band that covers zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values from calibration plots that cover zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Regions where test information restricted to the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} lie near zero. "
            "Regions where test information fitted to the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} lie near zero. "
            "Regions where test information anchored to the baseline model exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info} lie near zero."
        )
        m2_r16_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_r16, results=res, output_dir=str(out_dir))
        assert m2_r16_rep.count("remain smooth and are at least") == 3
        assert "Values estimated in the central band that covers zero were at least" in m2_r16_rep
        assert "Values reported in Table 4 that span the central band were at least" in m2_r16_rep
        assert "Values computed across the central band that covers zero were at least" in m2_r16_rep
        assert "Values from calibration plots that cover zero were at least" in m2_r16_rep
        assert "Regions where test information restricted to the central band was at least" in m2_r16_rep
        assert "Regions where test information fitted to the central band was at least" in m2_r16_rep
        assert "Regions where test information anchored to the baseline model was at least" in m2_r16_rep
        assert released_facts._b70_conflicts(m2_r16_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_r16_rep, results=res, output_dir=str(out_dir))[0] == m2_r16_rep

        # R16-M3: B70-4c "<participle> to equality" & non-restrictive ", where/which ...," relative asides in _match_sub_cl_end
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_r16 in (
            "\\subsection{Invariance}\nAlthough with loadings constrained to equality at the metric step, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAlthough under parameters fixed to equality at the metric step, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAlthough at the metric step, where loadings are equated, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAlthough at the metric step, which tests equal loadings, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward; whereas at the metric step, where loadings are equated, both change statistics are negative.",
            "\\subsection{Invariance}\nAt the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}), CFI edges upward, and whereas at the metric step, where loadings are equated, both change statistics are negative.",
        ):
            assert released_facts._b70_conflicts(s_ok_r16, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_r16, results=res_num, output_dir=str(out_dir))[0] == s_ok_r16


def test_b70_diff_review_r17_m1_m3(tmp_path: Path) -> None:
    res = _demo_results()
    with _activate(tmp_path) as out_dir:
        ntex, _ = _render_ntex_and_vals(res)
        (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")

        # R17-M1 (part a): complete subordinate clause with restrictive relative clause must NOT fuse with false main clause.
        for s_fn_m1 in (
            "Although no item that the model retains misfits, in this sample, test information exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}.",
            "Although no item that is retained misfits, in this sample, test information exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}.",
            "Although no item above that threshold misfits, in this sample, test information exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}.",
            "Although no item which shows skewness drops out, in the numeric model, the numeric model preserves the rank order of the two extreme items.",
            (
                "The worry-about-poor-marks item draws \\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}, "
                "the largest Strongly agree share, with none of these remaining adequate, in this sample, to match "
                "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}."
            ),
        ):
            assert len(released_facts._b70_conflicts(s_fn_m1, res, {}, str(out_dir), ntex)) == 1
            s_fn_m1_rep, _ = prose_checks.repair_reader_prose_artifacts(s_fn_m1, results=res, output_dir=str(out_dir))
            assert released_facts._b70_conflicts(s_fn_m1_rep, res, {}, str(out_dir), ntex) == []

        # R17-M1 (part b): where / in which / multi-word relative heads & irregular passive modifiers ("held equal") spared.
        m1_r17_spared = (
            "Test information peaks near zero, while no region where items cluster, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no region in which items cluster, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no item that has already been flagged, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no point that the baseline graded model includes, in this sample, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Test information peaks near zero, while no parameter held equal across groups, in this model, exceeds \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        assert released_facts.claim_number_conflict_findings(m1_r17_spared, ntex, [], res, output_dir=str(out_dir)) == []
        assert prose_checks.repair_reader_prose_artifacts(m1_r17_spared, results=res, output_dir=str(out_dir))[0] == m1_r17_spared

        # R17-M2: reduced-passive "shown/reported/noted in Figure/Table/Section" & preposition-followed homographs ("calibration plots in Figure 2", "model fits in Table 4")
        m2_r17 = (
            "Values shown in Figure 2 that the curve traces exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values shown in Figure 2 that the curve can trace remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values reported in Table 4 that appear in Figure 2 exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values reported in Table 4 that correspond to the central band exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values reported previously that the curve traces exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Estimates noted in Section 3 that reflect central precision exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values from calibration plots in Figure 2 that can vary across items remain smooth and exceed \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values from model fits in Table 4 that cover zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Values from point estimates in the central band that covers zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "Point estimates of test information that cover zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}. "
            "The item plots in Figure 2 that cover zero exceeded \\val{results.measurement_results.P4_grm.central_band_1sd_min_info}."
        )
        m2_r17_rep, _ = prose_checks.repair_reader_prose_artifacts(m2_r17, results=res, output_dir=str(out_dir))
        assert m2_r17_rep.count("remain smooth and are at least") == 2
        assert "Values shown in Figure 2 that the curve traces were at least" in m2_r17_rep
        assert "Values reported in Table 4 that appear in Figure 2 were at least" in m2_r17_rep
        assert "Values reported in Table 4 that correspond to the central band were at least" in m2_r17_rep
        assert "Values reported previously that the curve traces were at least" in m2_r17_rep
        assert "Estimates noted in Section 3 that reflect central precision were at least" in m2_r17_rep
        assert "Values from model fits in Table 4 that cover zero were at least" in m2_r17_rep
        assert "Values from point estimates in the central band that covers zero were at least" in m2_r17_rep
        assert "Point estimates of test information that cover zero were at least" in m2_r17_rep
        assert "The item plots in Figure 2 that cover zero were at least" in m2_r17_rep
        assert released_facts._b70_conflicts(m2_r17_rep, res, {}, str(out_dir), ntex) == []
        assert prose_checks.repair_reader_prose_artifacts(m2_r17_rep, results=res, output_dir=str(out_dir))[0] == m2_r17_rep

        # R17-M3: gerund-subject clauses, partitive "of which" asides, & passive "held equal" in B70-4c
        res_num = copy.deepcopy(res)
        res_num["measurement_results"]["P6_invariance_numeric_sensitivity"] = {
            "GRP_SEX": {
                "steps": [
                    {"step": "configural", "holds": True},
                    {"step": "metric", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                    {"step": "scalar", "holds": True, "delta_cfi": -0.001, "delta_rmsea": -0.002},
                ]
            }
        }
        ntex_num, _ = _render_ntex_and_vals(res_num)
        (out_dir / "numbers.tex").write_text(ntex_num, encoding="utf-8")

        for s_ok_r17 in (
            "\\subsection{Invariance}\nAlthough in this model, equating intercepts at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) raises CFI slightly, at the metric step both change statistics are negative.",
            "\\subsection{Invariance}\nAlthough at the metric step, both indices of which are small, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
            "\\subsection{Invariance}\nAlthough with loadings held equal across groups at the metric step, both change statistics are negative, at the scalar step (\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.2.delta_cfi}) CFI edges upward.",
        ):
            assert released_facts._b70_conflicts(s_ok_r17, res_num, {}, str(out_dir), ntex_num) == []
            assert prose_checks.repair_reader_prose_artifacts(s_ok_r17, results=res_num, output_dir=str(out_dir))[0] == s_ok_r17

        s_fn_r17 = (
            "\\subsection{Invariance}\nAlthough in this model, equating loadings at the metric step "
            "(\\val{results.measurement_results.P6_invariance.GRP_SEX.steps.1.delta_cfi}) lowers RMSEA, "
            "at the scalar step both change statistics are negative."
        )
        assert len(released_facts._b70_conflicts(s_fn_r17, res_num, {}, str(out_dir), ntex_num)) == 1
        s_fn_r17_rep, _ = prose_checks.repair_reader_prose_artifacts(s_fn_r17, results=res_num, output_dir=str(out_dir))
        assert released_facts._b70_conflicts(s_fn_r17_rep, res_num, {}, str(out_dir), ntex_num) == []

