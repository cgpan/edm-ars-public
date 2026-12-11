"""Phase 1f section 6 / Q30: BRR design columns and Table 1 descriptives."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.analysis_helpers import table1_brr, weighted_mean_brr
from src.data_extraction import brr_design_columns, collect_variables

REGISTRY_PATH = "data_registry/datasets/hsls09_public.yaml"


def _registry() -> dict:
    with open(REGISTRY_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _header() -> list[str]:
    return ["STU_ID", "W1STUDENT", "X1SES"] + [
        "W1STUDENT" + str(index).zfill(3) for index in range(1, 201)
    ]


def test_design_columns_name_the_row_key_and_the_wave_family() -> None:
    registry = _registry()
    columns = brr_design_columns(
        {"weighting": {"replicate_family": "base_year_student"}},
        registry,
        _header(),
    )
    assert columns["available"] is True
    assert columns["row_key"] == "STU_ID"
    assert columns["family"] == "base_year_student"
    assert columns["full_sample_weight"] == "W1STUDENT"
    assert len(columns["replicate_columns"]) == 200
    assert columns["replicate_columns"][0] == "W1STUDENT001"


def test_design_columns_default_to_the_base_year_family() -> None:
    columns = brr_design_columns({}, _registry(), _header())
    assert columns["family"] == "base_year_student"
    assert columns["defaulted"] is True


def test_collect_variables_carries_the_design_columns() -> None:
    class _Adapter:
        def get_protected_attributes(self):
            return []

    registry = _registry()
    wanted = collect_variables(
        {"research_question": "x", "weighting": {"replicate_family": "base_year_student"}},
        registry,
        _Adapter(),
        _header(),
    )
    assert wanted.get("STU_ID") == "design_row_key"
    assert wanted.get("W1STUDENT001") == "design_replicate"
    assert wanted.get("W1STUDENT200") == "design_replicate"


def _synthetic_frame() -> tuple[pd.DataFrame, list[str], np.ndarray]:
    rng = np.random.default_rng(42)
    n = 500
    frame = pd.DataFrame(
        {
            "W1STUDENT": rng.uniform(0.5, 2.0, n),
            "X1SES": rng.normal(0, 1, n),
            "X1SEX": rng.choice(["Male", "Female"], n),
        }
    )
    replicates = []
    for index in range(6):
        replicates.append("W1STUDENT" + str(index + 1).zfill(3))
        frame[replicates[-1]] = frame["W1STUDENT"] * rng.uniform(
            0.8, 1.2, n
        )
    return frame, replicates, frame["W1STUDENT"].to_numpy()


def test_table1_brr_reports_estimates_with_design_standard_errors() -> None:
    frame, replicates, weights = _synthetic_frame()
    payload = table1_brr(
        frame,
        ["X1SES", "X1SEX"],
        weight_col="W1STUDENT",
        replicate_columns=replicates,
        group_col=None,
    )
    assert payload["method"] == "BRR"
    assert payload["n_replicate_columns"] == 6
    numeric = [row for row in payload["rows"] if row["variable"] == "X1SES"]
    assert len(numeric) == 1
    assert numeric[0]["se"] > 0
    assert numeric[0]["ci_lower"] < numeric[0]["estimate"] < numeric[0]["ci_upper"]
    # The SE must be the BRR formula, not a model-based SE.
    values = frame["X1SES"].to_numpy()
    manual = weighted_mean_brr(values, weights, frame[replicates].to_numpy())
    assert abs(numeric[0]["se"] - manual["se"]) < 1e-12
    levels = [row for row in payload["rows"] if row["variable"] == "X1SEX"]
    assert {row["level"] for row in levels} == {"Male", "Female"}
    total = sum(row["estimate"] for row in levels)
    assert abs(total - 1.0) < 1e-9


def test_table1_brr_needs_replicate_columns() -> None:
    frame, _replicates, _weights = _synthetic_frame()
    try:
        table1_brr(
            frame,
            ["X1SES"],
            weight_col="W1STUDENT",
            replicate_columns=["W1STUDENT001"],
        )
    except ValueError as error:
        assert "replicate" in str(error)
    else:  # pragma: no cover
        raise AssertionError("table1_brr accepted a single replicate column")
