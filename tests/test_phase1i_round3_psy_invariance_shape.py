"""Phase 1i round-3 P6 invariance shape: steps is a LIST of step dicts.

Recorded r3 ho_psy_interest: invariance_ladder.R returns steps as a named list
(a JSON object -> Python dict). The generated analysis code assumed a list of
step dicts, iterated the dict's keys (strings) and raised
"'str' object has no attribute 'get'"; P6_invariance was recorded empty and the
required invariance table could not be built. psy_invariance now normalises the
returned steps to a list of step dicts (each carrying "step") and also records
steps_by_name; the table builder accepts both shapes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import analysis_helpers as helpers

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "output" / "p1i_smoke_r3_ho_psy_interest_identity_invariance_r1"
ITEMS = ["S1MENJOYING", "S1MWASTE", "S1MBORING", "S1MPERSON1", "S1MPERSON2"]
MODEL = "INT =~ S1MENJOYING + S1MWASTE + S1MBORING\nID =~ S1MPERSON1 + S1MPERSON2"


def _frame() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(
        {
            "S1MENJOYING": [4, 3, 2, 1, 4, 3, 2, 1],
            "S1MWASTE": [1, 2, 3, 4, 1, 2, 3, 4],
            "S1MBORING": [1, 2, 3, 4, 2, 3, 4, 1],
            "S1MPERSON1": [4, 4, 3, 3, 2, 2, 1, 1],
            "S1MPERSON2": [3, 4, 3, 2, 3, 2, 1, 1],
        }
    )
    group = pd.Series(["Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male"])
    return frame, group


def test_named_steps_are_normalised_to_a_list_of_step_dicts(monkeypatch) -> None:
    r_result = {
        "steps": {
            "configural": {"fit": {"cfi": 0.99, "rmsea": 0.02}, "holds": True},
            "metric": {"fit": {"cfi": 0.98}, "delta_cfi": -0.004, "holds": True},
            "scalar": {"fit": {"cfi": 0.97}, "delta_cfi": -0.01, "holds": False},
        },
        "decision_rule": "Chen 2007",
    }
    monkeypatch.setattr(
        "src.r_bridge.run_r_script", lambda *args, **kwargs: json.loads(json.dumps(r_result))
    )
    frame, group = _frame()
    result = helpers.psy_invariance(frame, group=group, model=MODEL, ordered=ITEMS)
    steps = result["steps"]
    assert isinstance(steps, list)
    assert [step["step"] for step in steps] == ["configural", "metric", "scalar"]
    # The generated-analysis idiom that used to crash must now work.
    assert [step.get("step") for step in steps] == ["configural", "metric", "scalar"]
    assert result["steps_by_name"]["metric"]["delta_cfi"] == pytest.approx(-0.004)


def test_a_column_name_string_instead_of_values_is_a_named_error() -> None:
    frame, _group = _frame()
    with pytest.raises(ValueError, match="not the column name"):
        helpers.psy_invariance(frame, group="X1SEX", model=MODEL)


def test_the_recorded_cell_ladder_returns_usable_steps() -> None:
    import shutil

    if not (CELL / "items_analytic.csv").is_file():
        pytest.skip("the round-3 ho_psy_interest recorded cell is absent")
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript is not installed on this host")
    import numpy as np

    raw = pd.read_csv(CELL / "items_analytic.csv")
    items = raw[[c for c in ITEMS if c in raw.columns]].copy()
    for column in items.columns:
        items[column] = pd.to_numeric(items[column], errors="coerce")
    for column in ("S1MWASTE", "S1MBORING"):
        if column in items.columns:
            items[column] = np.where(items[column].notna(), 5 - items[column], np.nan)
    result = helpers.psy_invariance(
        items, group=raw["X1SEX"], model=MODEL, ordered=list(items.columns)
    )
    assert "error" not in result, result.get("error")
    steps = result["steps"]
    assert isinstance(steps, list) and steps
    assert [step.get("step") for step in steps][:2] == ["configural", "metric"]
    assert result["n_analyzed"] > 0
