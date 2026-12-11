"""Batch 66: Round 119 root-cause repairs (fork-free, synthetic gen_* fixtures only)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from src import (
    dataset_texts,
    fact_sheet,
    manuscript_checks,
    numbers,
    prose_checks,
    registry_resolver,
    released_facts,
    tables,
)
from src.agents.data_engineer import DataEngineer
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]
MR = "results.measurement_results"
ITEMS = ("item_diff", "item_tense", "item_nerv", "item_help", "item_marks", "item_fail")
STEMS = {
    "item_diff": "I often worry that it will be difficult for me in mathematics classes",
    "item_tense": "I get very tense when I have to do mathematics homework",
    "item_nerv": "I get very nervous doing mathematics problems",
    "item_help": "I feel helpless when doing a mathematics problem",
    "item_marks": "I worry that I will get poor marks in mathematics",
    "item_fail": "I feel anxious about failing in mathematics",
}
THETA = [round(-3.0 + 0.25 * i, 2) for i in range(25)]
INFO = [
    0.135, 0.303, 0.678, 1.486, 3.124, 6.024, 10.005, 13.635, 15.687, 16.427, 16.499,
    16.322, 15.704, 14.525, 13.681, 14.873, 16.834, 15.76, 11.278, 6.474, 3.235,
    1.501, 0.673, 0.297, 0.13,
]
DIST = {
    "item_diff": {"1": 20.72, "2": 36.26, "3": 30.0, "4": 13.02},
    "item_tense": {"1": 15.0, "2": 30.0, "3": 40.0, "4": 15.0},
    "item_nerv": {"1": 14.0, "2": 25.0, "3": 44.81, "4": 16.19},
    "item_help": {"1": 10.67, "2": 21.96, "3": 48.0, "4": 19.37},
    "item_marks": {"1": 23.52, "2": 35.65, "3": 28.0, "4": 12.83},
    "item_fail": {"1": 24.87, "2": 33.0, "3": 27.53, "4": 14.6},
}


def _registry() -> dict:
    return {
        "name": "gen_mathanx_demo",
        "title": "Student Questionnaire Mathematics Anxiety Extract",
        "display_name": "Student Questionnaire Mathematics Anxiety",
        "data_file": "gen_mathanx_demo/extract.sav",
        "levels": {"student": 500},
        "temporal_order": ["wave_one"],
        "survey_design": {
            "cluster": {"available": True, "id_variable": "school_code"},
            "weights": {"available": True, "primary_weight": "student_wt"},
            "replicate_weights": {"available": False, "reason": "none in extract"},
        },
        "missingness": {"sentinel_codes_or_labels": [99]},
        "item_banks": {
            "anx_bank": {
                "scale_name": "Mathematics Anxiety",
                "items": list(ITEMS),
                "item_labels": dict(STEMS),
            }
        },
        "variables": {
            "outcomes": [],
            "predictors": {
                "background": [
                    {
                        "name": "gender_code",
                        "label": "Student gender",
                        "type": "categorical",
                        "wave": "wave_one",
                        "protected_attribute": True,
                        "codebook": {"real_value_labels": {"1": "Female", "2": "Male"}},
                    }
                ]
                + [
                    {"name": code, "label": STEMS[code], "type": "ordinal", "wave": "wave_one"}
                    for code in ITEMS
                ]
            },
        },
    }


def _activate(tmp_path: Path):
    folder = tmp_path / "run_reg_dir"
    folder.mkdir(parents=True, exist_ok=True)
    reg_bytes = yaml.safe_dump(_registry(), sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(reg_bytes)
    rec = {
        "path": "registry.yaml",
        "sha256": registry_resolver.sha256_of(reg_bytes),
        "source": str(folder / "registry.yaml"),
    }
    return registry_resolver.activated(folder, rec)


def _results(numeric_estimator: str = "ML") -> dict:
    items = [
        {
            "item": code,
            "item_label": STEMS[code],
            "label": STEMS[code][:48],
            "response_distribution": dict(DIST[code]),
        }
        for code in ITEMS
    ]
    return {
        "measurement_results": {
            "P1_ctt": {
                "cronbach_alpha": 0.92,
                "items": items,
                "category_extremes": {
                    "1": {
                        "max_item": "item_fail", "max_pct": 24.87,
                        "second_item": "item_marks", "second_pct": 23.52,
                        "min_item": "item_help", "min_pct": 10.67,
                    },
                    "2": {
                        "max_item": "item_diff", "max_pct": 36.26,
                        "second_item": "item_marks", "second_pct": 35.65,
                        "min_item": "item_help", "min_pct": 21.96,
                    },
                    "3": {
                        "max_item": "item_help", "max_pct": 48.0,
                        "second_item": "item_nerv", "second_pct": 44.81,
                        "min_item": "item_fail", "min_pct": 27.53,
                    },
                },
            },
            "P3_cfa": {
                "estimator": "WLSMV",
                "fit": {"cfi": 0.994, "tli": 0.99, "rmsea": 0.146, "srmr": 0.017},
                "fit_rule": {
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "rmsea": 0.06, "srmr": 0.08},
                    "overall_pass": False,
                    "rmsea_pass": False,
                },
            },
            "P4_grm": {
                "params": [
                    {"item": code, "a": 2.0, "b": [-0.8, 0.2, 1.3]} for code in ITEMS
                ],
                "theta_grid": list(THETA),
                "test_information": list(INFO),
            },
            "P6_invariance": {
                "gender_code": {
                    "estimator": "WLSMV",
                    "steps": [
                        {"step": "configural", "fit": {"cfi": 0.994, "rmsea": 0.149}},
                        {"step": "metric", "fit": {"cfi": 0.994, "rmsea": 0.134}, "delta_cfi": -0.00015704},
                    ],
                }
            },
            "P6_invariance_numeric_sensitivity": {
                "gender_code": {"estimator": numeric_estimator, "missing": "fiml"}
            },
        }
    }


def _write_dr(folder: Path, weight_column, weight_in_extract: bool) -> dict:
    dr = {
        "dataset": "gen_mathanx_demo",
        "analytic_n": 500,
        "survey_design": {
            "cluster_unit": "school",
            "cluster_in_extract": True,
            "cluster_in_analytic_file": False,
            "cluster_modeled": False,
            "n_clusters_in_extract": 154,
            "weight_column": weight_column,
            "weight_in_extract": weight_in_extract,
            "weight_modeled": False,
            "note": "x",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
    return dr


def _repair(text: str, folder: Path, res: dict) -> tuple[str, dict]:
    return prose_checks.repair_reader_prose_artifacts(text, output_dir=str(folder), results=res)


def _conflicts(text: str, res: dict, dr=None) -> list[dict]:
    return released_facts.claim_number_conflict_findings(text, "", [], res, data_report=dr)


# ---------------------------------------------------------------------------


def test_file_hygiene() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    assert re.findall(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", src) == []
    assert ("/" + "Users/") not in src
    assert "\t" not in src
    assert all(ord(ch) < 128 for ch in src)


def test_b66_1_true_minus_width_is_gated(tmp_path: Path) -> None:
    # No registry: the b154 values, written as literals.
    assert tables._text_width_pt("-.0002") == pytest.approx(30.681)
    assert tables._min_word_width_pt("-.0002") == pytest.approx(27.764)
    assert tables._atomic_cell_width("-.0002") == pytest.approx(31.681)
    assert tables._text_width_pt("[-.12, .34]") == pytest.approx(
        3.264 + 3.917 + 3.264 + 2 * 5.875 + 3.264 + 3.917 + 3.264 + 2 * 5.875 + 3.264
    )
    with _activate(tmp_path):
        assert tables._text_width_pt("-.0002") == pytest.approx(36.098)
        assert tables._text_width_pt("\\ensuremath{-}.0002") == pytest.approx(36.098)
        assert tables._min_word_width_pt("-.0002") == pytest.approx(37.098)
        assert tables._atomic_cell_width("-.0002") == pytest.approx(37.098)
        # A hyphen inside a word is not a minus.
        assert tables._text_width_pt("Chi-square") == pytest.approx(
            sum(tables._CHAR_WIDTHS_PT[ord(c)] for c in "Chi-square")
        )
        # Scaled plans stay at least as wide as the set math minus.
        assert tables._min_word_width_pt("-.5", 0.871) - 1.0 >= (7.778 + 2.778 + 5.0) - 1e-6


def _r119_tab0_cells() -> tuple[list[str], list[str], list[list[dict]]]:
    header = ["Grouping variable", "Step", "Chi-square", "df", "CFI", "RMSEA", "Delta CFI", "Delta RMSEA", "Holds"]
    kinds = ["text", "text", "nonnegative", "count", "proportion", "proportion", "estimate", "estimate", "text"]
    raw = [
        ["configural", "854.25", "18", ".994", ".149", "--", "--", "Reference"],
        ["metric", "882.54", "23", ".994", ".134", "-.0002", "-.015", "Yes"],
        ["scalar", "891.68", "34", ".994", ".110", ".000", "-.024", "Yes"],
    ]
    rows = []
    for vals in raw:
        row = [{"kind": "text", "text": "Student (Standardized) Gender"}]
        for kind, val in zip(kinds[1:], vals):
            cell = {"kind": kind, "text": val}
            if val == "--":
                cell["empty_reason"] = "not_applicable"
            row.append(cell)
        rows.append(row)
    return header, kinds, rows


def test_b66_1_r119_tab0_metric_column_fits_the_true_minus(tmp_path: Path) -> None:
    header, kinds, rows = _r119_tab0_cells()
    base = tables._plan_table_layout(header, kinds, rows, [])
    assert base["mode"] == "transpose"
    assert base["widths_pt"] == [74.57, 51.59, 33.64, 33.64]
    with _activate(tmp_path):
        new = tables._plan_table_layout(header, kinds, rows, [])
    assert new["mode"] == "transpose"
    assert new["widths_pt"][0:2] == [74.57, 51.59]
    assert new["widths_pt"][2] >= 37.09
    assert new["widths_pt"][3] == 33.64
    assert new["estimated_width_pt"] <= tables.TABLE_LINE_WIDTH_PT


def test_b66_2_grm_threshold_count_repair_and_check(tmp_path: Path) -> None:
    res = _results()
    folder = tmp_path / "out"
    folder.mkdir()
    sent = (
        "The model yields a discrimination parameter and two thresholds for each item, since "
        "four response categories imply three cumulative splits with the first absorbed into "
        "the location. Test information followed."
    )
    with _activate(tmp_path):
        out, rec = _repair(sent, folder, res)
        assert (
            "a discrimination parameter and three thresholds for each item, since four response "
            "categories imply three cumulative splits. Test information followed."
        ) in out
        assert rec["by_kind"].get("grm_threshold_count") == 1
        pre = [f for f in _conflicts(sent, res) if "threshold" in f["message"]]
        assert len(pre) == 1
        assert [f for f in _conflicts(out, res) if "threshold" in f["message"]] == []
        for neg in (
            "The graded model estimates K - 1 thresholds per item.",
            "The graded model estimates $K-1$ thresholds per item.",
            "The graded model estimates three thresholds for each item.",
            "The model estimates three thresholds per item, not two thresholds per item.",
            "Unlike a location-plus-offsets model with two thresholds per item, the graded "
            "response model estimates three thresholds per item.",
            "The graded response model does not estimate two thresholds per item.",
        ):
            out_n, _r = _repair(neg, folder, res)
            assert out_n == neg
            assert [f for f in _conflicts(neg, res) if "threshold" in f["message"]] == []
    out_hw, _r = _repair(sent, folder, res)
    assert out_hw == sent


def test_b66_3_weight_in_extract_repair_check_and_note(tmp_path: Path) -> None:
    res = _results()
    folder = tmp_path / "out"
    dr = _write_dr(folder, "student_wt", False)
    text = (
        "The sampling weight is documented in the extract but is not applied. "
        "The extract carries a school identifier with \\val{data_report.survey_design.n_clusters_in_extract} "
        "clusters and a student sampling weight, but neither enters the estimation."
    )
    with _activate(tmp_path):
        out, rec = _repair(text, folder, res)
        assert "The sampling weight is documented in the survey codebook rather than the extract but is not applied." in out
        assert (
            "The extract carries a school identifier with \\val{data_report.survey_design.n_clusters_in_extract} "
            "clusters, and the survey documents a student sampling weight, but neither enters the estimation."
        ) in out
        assert rec["by_kind"].get("weight_in_extract") == 2
        pre = [f for f in _conflicts(text, res, dr) if "weight" in f["message"]]
        assert len(pre) == 2
        assert [f for f in _conflicts(out, res, dr) if "weight" in f["message"]] == []
        for neg_w in (
            "Neither the cluster nor the sampling weight is documented in the extract.",
            "Whether the extract carries a sampling weight is checked first.",
            "If the extract carries a sampling weight, weights are applied.",
            "The report never claims that the extract carries a sampling weight.",
        ):
            out_nw, _rnw = _repair(neg_w, folder, res)
            assert out_nw == neg_w
            assert [f for f in _conflicts(neg_w, res, dr) if "weight" in f["message"]] == []
        # No weight column recorded: check only, never assert a weight exists.
        folder2 = tmp_path / "out_noweight"
        dr2 = _write_dr(folder2, None, False)
        out2, _r = _repair(text, folder2, res)
        assert out2 == text
        assert len([f for f in _conflicts(text, res, dr2) if "weight" in f["message"]]) == 2
        # Weight present in the extract: nothing to do.
        folder3 = tmp_path / "out_inextract"
        dr3 = _write_dr(folder3, "student_wt", True)
        out3, _r = _repair(text, folder3, res)
        assert out3 == text
        assert [f for f in _conflicts(text, res, dr3) if "weight" in f["message"]] == []
        # The collector reads data_report.json from the run folder.
        (folder / "paper.tex").write_text(text, encoding="utf-8")
        (folder / "results.json").write_text(json.dumps(res), encoding="utf-8")
        coll = released_facts.collect_observed_fact_findings(output_dir=str(folder))
        assert len([f for f in coll if "weight" in str(f.get("message"))]) == 2
    out_hw, _r = _repair(text, folder, res)
    assert out_hw == text

    # DataEngineer survey_design note on a generated run.
    def _note(cols: list[str], ds: str = "gen_mathanx_demo") -> str:
        de = object.__new__(DataEngineer)
        de.ctx = SimpleNamespace(output_dir=str(tmp_path), dataset_name=ds)
        de._registry = _registry()
        de._extraction = SimpleNamespace(path=str(tmp_path / "missing.csv"), columns=cols)
        report: dict = {"dataset": ds}
        de._populate_generated_survey_design(report, list(ITEMS))
        return str((report.get("survey_design") or {}).get("note") or "")

    absent = _note(["school_code", *ITEMS])
    assert absent.endswith(
        "the survey's sampling weight is documented in its codebook, is absent from the host "
        "data extract, and is not applied."
    )
    present = _note(["school_code", "student_wt", *ITEMS])
    assert present.endswith("sampling weights are not applied.")
    assert _note(["school_code", *ITEMS], ds="hsls09_public") == ""


def test_b66_4_category_descriptor_against_item_stems(tmp_path: Path) -> None:
    res = _results()
    folder = tmp_path / "out"
    folder.mkdir()
    k = MR + ".P1_ctt.category_extremes"
    sent = (
        "The two worry items, by contrast, attract the largest strongly agree shares, at "
        "\\val{" + k + ".1.max_pct} for the item on failing in mathematics and "
        "\\val{" + k + ".1.second_pct} for the item on poor marks."
    )
    with _activate(tmp_path):
        out, rec = _repair(sent, folder, res)
        assert out.startswith("The two items, by contrast, attract the largest strongly agree shares")
        assert rec["by_kind"].get("category_descriptor") == 1
        assert len([f for f in _conflicts(sent, res) if "descriptor" in f["message"]]) == 1
        assert [f for f in _conflicts(out, res) if "descriptor" in f["message"]] == []
        # Positive derivational stem ("helplessness" ~ "helpless") on a wrong extreme:
        sent_deriv = (
            "The helplessness item attracts the largest strongly agree share at "
            "\\val{" + k + ".1.max_pct}."
        )
        out_deriv, rec_deriv = _repair(sent_deriv, folder, res)
        assert out_deriv == (
            "The item attracts the largest strongly agree share at \\val{" + k + ".1.max_pct}."
        )
        assert rec_deriv["by_kind"].get("category_descriptor") == 1
        assert len([f for f in _conflicts(sent_deriv, res) if "descriptor" in f["message"]]) == 1
        negatives = (
            # r119 L434: true (helplessness ~ helpless).
            "The largest share of any single response category was the \\emph{Disagree} option on "
            "the helplessness item, chosen by \\val{" + k + ".3.max_pct} of students.",
            # nervousness ~ nervous (second largest disagree share).
            "The nervousness item has the second largest share of disagree responses at "
            "\\val{" + k + ".3.second_pct}.",
            # Singular NP in a 2-key comparison/range sentence:
            "From the helplessness item at \\val{" + k + ".1.min_pct} to \\val{" + k + ".1.max_pct}, "
            "the largest share exceeds the smallest.",
            "The helplessness item sits at \\val{" + k + ".1.min_pct}, whereas the largest share "
            "reaches \\val{" + k + ".1.max_pct}.",
            # Contrast / subordinate NP before a generic main-clause subject:
            "Unlike the worry items, the largest share is \\val{" + k + ".1.max_pct}.",
            "While the worry items are broad, the largest share is \\val{" + k + ".1.max_pct}.",
            # r119 L294: missingness keys, not a category share.
            "Missingness ranges from \\val{data_report.missingness_summary.item_help.pct_missing} for "
            "the item on feeling helpless to \\val{data_report.missingness_summary.item_diff.pct_missing} "
            "and \\val{data_report.missingness_summary.item_marks.pct_missing} for the two worry items.",
            # A construct word that is no item's stem is not judged.
            "The two anxiety items attract the largest strongly agree shares, at "
            "\\val{" + k + ".1.max_pct} and \\val{" + k + ".1.second_pct}.",
            # Both cited extremes carry the descriptor.
            "The two worry items attract the largest agree shares, at \\val{" + k + ".2.max_pct} "
            "and \\val{" + k + ".2.second_pct}.",
        )
        for neg in negatives:
            out_n, _r = _repair(neg, folder, res)
            assert out_n == neg
            assert [f for f in _conflicts(neg, res) if "descriptor" in f["message"]] == []
    out_hw, _r = _repair(sent, folder, res)
    assert out_hw == sent


def test_b66_5_trait_value_paired_with_the_clause_key(tmp_path: Path) -> None:
    res = _results()
    ti = MR + ".P4_grm.test_information"
    first = (
        "Information was lowest at the two extremes of the grid, \\val{" + ti + ".24} at the upper "
        "endpoint and \\val{" + ti + ".0} at the lower endpoint, and highest at \\val{" + ti + ".16} "
        "at a trait value of one."
    )
    second = (
        "Beyond a trait value of about two in either direction, information fell below "
        "\\val{" + ti + ".21}."
    )
    with _activate(tmp_path):
        assert [f for f in _conflicts(first, res) if "trait value" in f["message"]] == []
        cross_clause = (
            "Information fell to \\val{" + ti + ".24}, and at a trait value of one it reached "
            "\\val{" + ti + ".16}."
        )
        assert [f for f in _conflicts(cross_clause, res) if "trait value" in f["message"]] == []
        no_clause_key = (
            "Information fell to \\val{" + ti + ".24} at the upper tail, and at a trait value of "
            "one precision remained high."
        )
        assert [f for f in _conflicts(no_clause_key, res) if "trait value" in f["message"]] == []
        hits = [f for f in _conflicts(second, res) if "trait value" in f["message"]]
        assert len(hits) == 1
        ok = "Beyond a trait value of about 2.25 in either direction, information fell to \\val{" + ti + ".21}."
        assert [f for f in _conflicts(ok, res) if "trait value" in f["message"]] == []
    assert [f for f in _conflicts(second, res) if "trait value" in f["message"]] == []


def test_o1_enumeration_back_reference_and_single_survivor(tmp_path: Path) -> None:
    res = _results()
    folder = tmp_path / "out"
    folder.mkdir()
    inline = (
        "Three gaps follow from this synthesis. First, A is thin. Second, B is thin.\n\n"
        "This study addresses the three gaps with one design."
    )
    multi = (
        "Three gaps in the literature motivate the study.\n\n"
        "First, the three gaps view A.\n\n"
        "Second, B is thin.\n\n"
        "This study addresses the three gaps with one design."
    )
    all_two = (
        "Three gaps follow from this synthesis. First, A is thin. Second, B is thin.\n\n"
        "We address all three gaps here."
    )
    all_three = (
        "Four gaps follow from this synthesis. First, A. Second, B. Third, C.\n\n"
        "We address all four gaps here."
    )
    survivor = (
        "Two further boundaries deserve statement. First, the passing ladder and the failing "
        "fit answer different questions."
    )
    with _activate(tmp_path):
        out, rec = _repair(inline, folder, res)
        assert "Two gaps follow" in out and "addresses the two gaps" in out
        assert rec["by_kind"].get("enumeration_backref") == 1
        out, _r = _repair(multi, folder, res)
        assert "Two gaps in the literature" in out
        assert "First, the three gaps view A." in out
        assert "addresses the two gaps" in out
        out, _r = _repair(all_two, folder, res)
        assert "We address both gaps here." in out
        out, _r = _repair(all_three, folder, res)
        assert "Three gaps follow" in out and "We address all three gaps here." in out
        prev_mod = (
            "Three previous gaps follow from this synthesis. First, A is thin. Second, B is thin.\n\n"
            "This study addresses the three gaps with one design."
        )
        out_pm, _rpm = _repair(prev_mod, folder, res)
        assert "Two previous gaps follow" in out_pm and "addresses the two gaps" in out_pm
        out, rec = _repair(survivor, folder, res)
        assert out == (
            "One further boundary deserves statement. The passing ladder and the failing fit "
            "answer different questions."
        )
        assert rec["by_kind"].get("two_first_single_survivor") == 1
        survivor_val_also = (
            "Two further boundaries deserve statement for the \\val{data_report.analytic_n} "
            "students. First, the numeric ladder also reaches scalar invariance."
        )
        out_va, rec_va = _repair(survivor_val_also, folder, res)
        assert out_va == (
            "One further boundary deserves statement for the \\val{data_report.analytic_n} "
            "students. The numeric ladder also reaches scalar invariance."
        )
        assert rec_va["by_kind"].get("two_first_single_survivor") == 1
        for neg in (
            survivor + " Second, the grid is coarse.",
            "Two further analyses deserve statement. First, the ladder.",
            "Two further boundaries deserve statement. First, \\textit{x} differs.",
        ):
            out_n, _r = _repair(neg, folder, res)
            if neg.startswith("Two further boundaries deserve statement. First, \\textit"):
                assert out_n == "One further boundary deserves statement. \\textit{x} differs."
            else:
                assert out_n == neg
    out_hw, _r = _repair(inline, folder, res)
    assert "the three gaps" in out_hw
    out_hw2, _r = _repair(survivor, folder, res)
    assert out_hw2 == survivor


def test_o2_numeric_ladder_with_mlr(tmp_path: Path) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    sent = "A numeric sensitivity ladder repeats the sequence with MLR and FIML handling and is reported separately."
    res = _results("ML")
    with _activate(tmp_path):
        out, _r = _repair(sent, folder, res)
        assert "repeats the sequence with ML and FIML handling" in out
        assert len([f for f in _conflicts(sent, res) if "MLR" in f["message"]]) == 1
        assert [f for f in _conflicts(out, res) if "MLR" in f["message"]] == []
        plain = "The invariance ladder was estimated with MLR throughout."
        assert _repair(plain, folder, res)[0] == plain
        cross1 = "Unlike the numeric sensitivity ladder, the primary invariance ladder was estimated with MLR."
        assert _repair(cross1, folder, res)[0] == cross1
        assert [f for f in _conflicts(cross1, res) if "MLR" in f["message"]] == []
        cross2 = (
            "While the primary invariance ladder was estimated with MLR, a numeric sensitivity "
            "ladder repeats the sequence with ML."
        )
        assert _repair(cross2, folder, res)[0] == cross2
        assert [f for f in _conflicts(cross2, res) if "MLR" in f["message"]] == []
        assert _repair(sent, folder, _results("MLR"))[0] == sent
    assert _repair(sent, folder, res)[0] == sent


def test_o3a_spelled_out_fit_subject_is_clause_local(tmp_path: Path) -> None:
    res = _results()
    c = MR + ".P3_cfa"
    tex = (
        "The comparative fit index was \\val{" + c + ".fit.cfi} and the Tucker-Lewis index was "
        "\\val{" + c + ".fit.tli}, both above the \\val{" + c + ".fit_rule.thresholds.cfi} target, "
        "and the standardized root mean square residual was \\val{" + c + ".fit.srmr}, below the "
        "\\val{" + c + ".fit_rule.thresholds.srmr} threshold.\n"
    )
    facts = fact_sheet.build_fact_sheet(res, {"analytic_n": 500})
    before = [f for f in fact_sheet.role_findings(tex, facts) if f["code"] == "fact_role_mismatch"]
    assert len(before) == 1
    with _activate(tmp_path):
        after = [f for f in fact_sheet.role_findings(tex, facts) if f["code"] == "fact_role_mismatch"]
        assert after == []
        wrong = (
            "The comparative fit index was \\val{" + c + ".fit.cfi}, and the root mean square error "
            "of approximation was \\val{" + c + ".fit.rmsea}, above the \\val{" + c
            + ".fit_rule.thresholds.srmr} threshold.\n"
        )
        assert len([f for f in fact_sheet.role_findings(wrong, facts) if f["code"] == "fact_role_mismatch"]) == 1


def test_o3b_difference_role_needs_the_same_clause(tmp_path: Path) -> None:
    res = _results()
    ntex = numbers.render_macros(numbers.inventory(res, {"analytic_n": 500}))
    key = MR + ".P6_invariance.gender_code.steps.0.fit.cfi"
    tex = (
        "The configural model, which allowed loadings and thresholds to differ freely across "
        "gender, had a CFI of \\val{" + key + "}.\n"
    )
    near = "The two alpha estimates differ by less than \\val{" + MR + ".P1_ctt.cronbach_alpha}.\n"
    assert len(released_facts.key_role_mismatch_findings(tex, ntex)) == 1
    with _activate(tmp_path):
        assert released_facts.key_role_mismatch_findings(tex, ntex) == []
        assert len(released_facts.key_role_mismatch_findings(near, ntex)) == 1


def test_o3c_generated_abstract_word_bounds(tmp_path: Path) -> None:
    words = " ".join(["scale"] * 120)
    tex = "\\begin{abstract}\n" + words + " in 1,200 students with a factor model.\n\\end{abstract}\n"
    gen = {"dataset": "gen_mathanx_demo", "task_type": "psychometrics"}
    hw = {"dataset": "hsls09_public", "task_type": "psychometrics"}
    gen_msgs = [f.message for f in manuscript_checks.check_abstract_contract(tex, gen) if f.code == "MS_ABSTRACT_CONTRACT"]
    hw_msgs = [f.message for f in manuscript_checks.check_abstract_contract(tex, hw) if f.code == "MS_ABSTRACT_CONTRACT"]
    assert not any("the contract is" in m for m in gen_msgs)
    assert any("the contract is 150-250" in m for m in hw_msgs)
    long_tex = tex.replace(words, " ".join(["scale"] * 160))
    long_msgs = [f.message for f in manuscript_checks.check_abstract_contract(long_tex, gen) if f.code == "MS_ABSTRACT_CONTRACT"]
    assert any("the contract is 115-150" in m for m in long_msgs)


def test_o3d_generated_vocabulary_rewrites(tmp_path: Path) -> None:
    tex = (
        "\\section{Introduction}\n"
        "These studies establish that the battery is feasible for short scales. "
        "It does so with the full ordinal battery rather than one coefficient. "
        "This study addresses the gaps with a single ordinal measurement battery for the items. "
        "It contributes a complete ordinal measurement battery for that scale. "
        "The contribution is a within-corpus measurement battery. "
        "This measurement battery does not address prediction. "
        "It is the competitor this study's locked single-factor specification could not test.\n"
    )
    with _activate(tmp_path):
        out, rec = prose_checks.repair_pipeline_vocabulary(tex)
        assert rec["survivors"] == []
        for phrase in (
            "that the set of analyses is feasible",
            "the full set of ordinal analyses",
            "a single set of ordinal measurement analyses",
            "a complete set of ordinal measurement analyses",
            "a within-corpus measurement evaluation",
            "This measurement evaluation does not",
            "pre-specified single-factor specification",
        ):
            assert phrase in out
    out_hw, rec_hw = prose_checks.repair_pipeline_vocabulary(tex)
    assert "battery" in rec_hw["survivors"] and "locked" in rec_hw["survivors"]
    assert "single ordinal measurement battery" in out_hw


def _orch_case(tmp_path: Path, dataset: str) -> dict:
    spec = {
        "dataset": dataset,
        "task_type": "psychometrics",
        "method_battery": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "grouping_vars": ["gender_code"],
    }
    res_obj = {
        "engine": {"status": "ok"},
        "measurement_results": {
            "P1_ctt": {"cronbach_alpha": 0.92, "items": [{"item": "item_fail"}]},
            "P2_omega": {"omega_total": 0.95},
            "P3_cfa": {"fit": {"cfi": 0.99}, "loadings": [{"item": "item_fail", "est_std": 0.85}]},
            "P4_grm": {"theta_grid": [-1.0, 0.0, 1.0], "test_information": [5.0, 14.0, 6.0]},
            "P5_dif": {"gender_code": {"items": [{"item": "item_fail", "delta_pseudo_r2": 0.002}]}},
            "P6_invariance": {"gender_code": {"steps": [{"step": "configural", "fit": {"cfi": 0.99}}]}},
        },
        "figures_generated": ["psy_fig1_information.pdf", "psy_fig_a1_loadings.pdf"],
        "figures_metadata": [
            {"file": "psy_fig1_information.pdf", "model": "GRM", "n": 500},
            {"file": "psy_fig_a1_loadings.pdf", "model": "WLSMV CFA", "n": 500},
        ],
        "warnings": [],
        "errors": [],
        "validation_passed": True,
    }
    case = tmp_path / dataset
    case.mkdir()
    for fid in ("psy_fig1_information", "psy_fig2_dif", "psy_fig_a1_loadings"):
        (case / f"{fid}.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        (case / f"fig_{fid}.json").write_text(
            json.dumps(
                {"id": fid, "file": f"{fid}.pdf", "recorded": True, "schema_version": "2.0", "source": "plot_helpers"}
            ),
            encoding="utf-8",
        )
    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        output_dir=str(case),
        dataset_name=dataset,
        research_spec=spec,
        locked_research_spec=spec,
        results_object=res_obj,
        display_generation={},
    )
    orch._log = lambda *_a, **_kw: None
    orch._persist_results_object = lambda: (case / "results.json").write_text(
        json.dumps(orch.ctx.results_object), encoding="utf-8"
    )
    with patch(
        "src.figure_contract.generate_missing_displays",
        return_value=[{"id": "psy_fig2_dif", "generated": True, "reason": "host-built"}],
    ):
        orch._generate_missing_required_displays()
    return res_obj


def test_o4_figure_metadata_stubs_are_replaced(tmp_path: Path) -> None:
    gen = _orch_case(tmp_path, "gen_mathanx_demo")
    meta = gen["figures_metadata"]
    assert len(meta) == 3
    assert all(m.get("schema_version") == "2.0" for m in meta)
    assert sorted(m["file"] for m in meta) == [
        "psy_fig1_information.pdf", "psy_fig2_dif.pdf", "psy_fig_a1_loadings.pdf"
    ]
    hw = _orch_case(tmp_path, "hsls09_public")
    assert len(hw["figures_metadata"]) == 5


def test_commit3_writer_psychometrics_guidance(tmp_path: Path) -> None:
    raw = yaml.safe_load(
        (ROOT / "agent_prompts" / "writer_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]
    with _activate(tmp_path):
        sub = dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "gen_mathanx_demo")
    assert "K - 1 thresholds per item" in sub
    assert "P4_grm.theta_grid" in sub
    assert "weight_in_extract" in sub
    assert dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "hsls09_public") == raw
