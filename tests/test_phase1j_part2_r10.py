"""Round ten (2026-11-09, N11 Part 2): M7's gain from its own record.

Owner-approved with prompt N11 Part 2: when estimates.M7 records numeric
policy_value, value_treat_all and value_treat_none and its
value_gain_vs_best_constant is missing, null or not a finite number, the ITR
contract fills the gain with the helper's own formula
(policy_value - max(value_treat_all, value_treat_none)) and records the
provenance - never an interval end. A recorded gain that disagrees with that
formula by more than 1e-9 is recorded as a disagreement, and for a spec whose
declared primary result is that key the declared-primary check fails; nothing
else is filled or overwritten.

No model call, no paid call; the locked ITR fixture and synthetic records.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import itr_contract  # noqa: E402
from src.release import primary_analysis_status  # noqa: E402

FIX = ROOT / "runs" / "fixtures"
GAIN = "estimates.M7.value_gain_vs_best_constant"
LEAF = "value_gain_vs_best_constant"


def _spec(name: str) -> dict:
    return json.loads((FIX / (name + ".json")).read_text(encoding="utf-8"))


def _results(**m7_overrides) -> dict:
    m7 = {
        "policy_value": 1.0,
        "value_treat_all": 0.8,
        "value_treat_none": 0.5,
        "value_gain_vs_best_constant": None,
        "gain_ci_lower": -0.1,
        "gain_ci_upper": 0.1,
    }
    m7.update(m7_overrides)
    return {"estimates": {"M7": m7}}


def test_the_fill_uses_the_helpers_formula_and_records_provenance() -> None:
    results = _results()
    itr_contract.ensure_primary_analysis_keys(results)
    m7 = results["estimates"]["M7"]
    assert m7[LEAF] == pytest.approx(0.2)  # 1.0 - max(0.8, 0.5)
    derived = m7["value_gain_vs_best_constant_derived"]
    assert derived == {LEAF: itr_contract.M7_GAIN_FORMULA}
    assert "no fabrication" in m7["value_gain_source"]
    # Never an interval end, never anything else.
    assert m7["gain_ci_lower"] == pytest.approx(-0.1)
    assert m7["gain_ci_upper"] == pytest.approx(0.1)
    assert set(m7) == {
        "policy_value", "value_treat_all", "value_treat_none",
        "value_gain_vs_best_constant", "gain_ci_lower", "gain_ci_upper",
        "value_gain_vs_best_constant_derived", "value_gain_source",
    }


def test_the_fill_makes_the_declared_primary_check_pass() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _results()
    itr_contract.ensure_itr_contract(results, spec)
    status = primary_analysis_status(spec, results)
    assert status["missing_keys"] == []
    assert status["error_keys"] == []
    assert status["failed"] is False
    assert "disagreement" not in json.dumps(results["estimates"]["M7"])


def test_no_fill_when_one_of_the_three_values_is_missing() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _results()
    del results["estimates"]["M7"]["value_treat_none"]
    itr_contract.ensure_itr_contract(results, spec)
    m7 = results["estimates"]["M7"]
    assert m7[LEAF] is None
    assert "value_gain_vs_best_constant_derived" not in m7
    assert "value_gain_source" not in m7
    status = primary_analysis_status(spec, results)
    assert status["failed"] is True
    assert GAIN in (status["missing_keys"] + status["error_keys"])


def test_a_disagreeing_gain_blocks_the_declared_primary_check() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _results(value_gain_vs_best_constant=0.5)  # formula gives 0.2
    itr_contract.ensure_itr_contract(results, spec)
    m7 = results["estimates"]["M7"]
    # The recorded number is kept; the disagreement is recorded on the record.
    assert m7[LEAF] == pytest.approx(0.5)
    disagreement = m7["value_gain_vs_best_constant_disagreement"]
    assert disagreement["recorded"] == pytest.approx(0.5)
    assert disagreement["computed"] == pytest.approx(0.2)
    assert disagreement["difference"] == pytest.approx(0.3)
    assert disagreement["tolerance"] == pytest.approx(1e-9)
    status = primary_analysis_status(spec, results)
    assert status["failed"] is True
    assert any(GAIN in str(message) for message in status["run_errors"])


def test_a_disagreeing_gain_blocks_only_a_spec_that_declares_that_key() -> None:
    x1_spec = _spec("spec_x1mtheff_itr")
    results = _results(value_gain_vs_best_constant=0.5)
    results["estimates"]["M1"] = {
        "att": 0.031,
        "ci_lower": 0.012,
        "ci_upper": 0.05,
    }
    itr_contract.ensure_itr_contract(results, x1_spec)
    assert "value_gain_vs_best_constant_disagreement" in results["estimates"]["M7"]
    assert results.get("errors") in (None, [])
    status = primary_analysis_status(x1_spec, results)
    assert status["failed"] is False


def test_an_agreeing_gain_is_left_as_it_is() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    recorded = 1.0 - max(0.8, 0.5)
    results = _results(value_gain_vs_best_constant=recorded)
    itr_contract.ensure_itr_contract(results, spec)
    m7 = results["estimates"]["M7"]
    assert m7[LEAF] == pytest.approx(recorded)
    assert "value_gain_vs_best_constant_disagreement" not in m7
    assert "value_gain_vs_best_constant_derived" not in m7
    status = primary_analysis_status(spec, results)
    assert status["failed"] is False


def test_the_fill_and_disagreement_handling_are_idempotent() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _results(value_gain_vs_best_constant=0.5)
    itr_contract.ensure_itr_contract(results, spec)
    first = json.dumps(results, sort_keys=True)
    itr_contract.ensure_itr_contract(results, spec)
    assert json.dumps(results, sort_keys=True) == first
