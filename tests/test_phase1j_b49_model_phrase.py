"""Batch 49 (49.4): a figure note's model phrase keeps the estimand's capitals.

Round 110's causal figure notes (the love plot and its appendix copy) printed
"Model: Propensity-score matching att": _normalise_model_phrase consumed the
label's tokens of "M2 propensity-score matching (ATT)" and appended the leftover
lower-cased. A leftover token the analysis wrote in capitals now keeps them; every
other leftover token is lower-cased as before.

Every fixture is carried here (round 110's recorded method names are quoted from
its results.json); nothing reads or writes a recorded output folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("method_name", "expected"),
    [
        ("M2 propensity-score matching (ATT)", "Propensity-score matching ATT"),
        ("M2 propensity-score-matching (ATT)", "Propensity-score matching ATT"),
        ("M3 inverse-probability weighting (ATT)", "Inverse-probability weighting ATT"),
        ("M3 inverse-probability weighting (ATE)", "Inverse-probability weighting ATE"),
    ],
)
def test_the_estimand_keeps_its_capitals(method_name: str, expected: str) -> None:
    from src import plot_helpers

    assert plot_helpers._normalise_model_phrase(method_name) == expected
    assert plot_helpers._clean_model(method_name)[0] == expected


@pytest.mark.parametrize(
    ("method_name", "expected"),
    [
        ("M6 doubly-robust policy learning", "Doubly-robust policy learning"),
        ("M5 causal forest", "Causal forest"),
        ("M1 regression adjustment (conditional effect)", "Regression adjustment conditional effect"),
        ("M2 propensity-score matching (att)", "Propensity-score matching att"),
        ("Graded response model", "Graded response model"),
    ],
)
def test_other_phrases_are_unchanged(method_name: str, expected: str) -> None:
    from src import plot_helpers

    assert plot_helpers._normalise_model_phrase(method_name) == expected


def test_the_love_plot_note_prints_att(tmp_path: Path) -> None:
    from src.figure_contract import generate_missing_displays

    results = {
        "estimand": "ATT",
        "analytic_n": 6142,
        "n_treated": 3844,
        "n_control": 2298,
        "estimates": {"M2": {"method_name": "M2 propensity-score matching (ATT)", "point_estimate": 0.003,
                             "se": 0.008, "ci_lower": -0.013, "ci_upper": 0.02}},
        "balance_diagnostics": {"M2": {"pre_adjustment_smd": {"X1SEX": 0.05, "X1SES": 0.4},
                                       "post_adjustment_smd": {"X1SEX": 0.01, "X1SES": 0.03}}},
    }
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(
        json.dumps({"dataset": "hsls09_public", "analytic_n": 6142, "outcome_type": "binary"}), encoding="utf-8")
    spec = {"task_type": "causal_soo", "required_displays": [
        {"id": "cau_fig2_love", "kind": "figure", "title": "Standardized Mean Differences Before and After Adjustment",
         "required": True, "main_text": True, "helper": "love_plot", "estimand": "standardized_mean_difference"},
    ]}
    outcomes = generate_missing_displays(spec, results, str(tmp_path))
    assert outcomes[0]["generated"] is True, outcomes[0]
    sidecar = json.loads((tmp_path / "fig_cau_fig2_love.json").read_text(encoding="utf-8"))
    assert sidecar["model"] == "Propensity-score matching ATT"
    assert "Model: Propensity-score matching ATT;" in sidecar["note"]
    assert " att" not in sidecar["note"] and " att" not in sidecar["caption_plain"]
