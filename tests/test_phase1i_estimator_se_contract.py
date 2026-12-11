"""Round-5 estimator-SE recording flags (no number is rewritten).

Batch dev-B adjudication: ho_cau r2 M4 recorded SE .0775 and x4college r1 M5
.0747 against peer SEs .0064-.0145 (10.2x the cell median). M5 built its SE from
the mean pointwise CATE interval (a heterogeneity band, not the ATE sampling
SE); M4 used a hand-written AIPW influence function. The contract records that
the SE is suspect with its comparator, leaving the certified-helper fix
separate.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.analysis_output_contract import (
    SE_ANOMALY_RATIO,
    flag_estimator_se_anomalies,
)

ROOT = Path(__file__).resolve().parents[1]


def _recorded(cell: str) -> dict:
    path = ROOT / "output" / cell / "results.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def test_ho_cau_r2_m4_se_is_flagged_with_its_comparator() -> None:
    results = _recorded("p1i_ho_cau_apmath_college_r2")
    flag_estimator_se_anomalies(results)
    flagged = results["estimator_se_anomalies"]
    assert flagged["ratio_threshold"] == SE_ANOMALY_RATIO
    methods = {row["method"]: row for row in flagged["methods"]}
    assert set(methods) == {"M4"}
    assert methods["M4"]["ratio"] == pytest.approx(10.2, abs=0.1)
    assert results["estimates"]["M4"]["se_recorded_suspect"] is True
    assert results["estimates"]["M4"]["se_comparator_median"] == pytest.approx(
        flagged["comparator_median_se"]
    )
    # The recorded number is not rewritten.
    assert results["estimates"]["M4"]["se"] == pytest.approx(0.07751571291739126)


def test_x4college_r1_m5_se_is_flagged() -> None:
    results = _recorded("p1i_x1mtheff_x4college_r1")
    flag_estimator_se_anomalies(results)
    methods = {row["method"] for row in results["estimator_se_anomalies"]["methods"]}
    assert methods == {"M5"}
    assert results["estimates"]["M5"]["se_recorded_suspect"] is True


def test_a_normal_cell_is_not_flagged_and_is_idempotent() -> None:
    results = _recorded("p1i_ho_cau_apmath_college_r1")
    flag_estimator_se_anomalies(results)
    assert "estimator_se_anomalies" not in results
    assert not any(
        estimate.get("se_recorded_suspect")
        for estimate in (results.get("estimates") or {}).values()
        if isinstance(estimate, dict)
    )


def test_small_batteries_are_left_alone() -> None:
    payload = {"estimates": {"M1": {"se": 0.01}, "M2": {"se": 0.5}}}
    before = copy.deepcopy(payload)
    assert flag_estimator_se_anomalies(payload) == before
    assert "estimator_se_anomalies" not in payload