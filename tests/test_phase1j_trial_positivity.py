"""The fix trial (2026-11-10), repair 4: the fraction discarded is the guard's.

Round 2's ho_cau paper said "The fraction of treated students discarded by the
rule was 0.40". The guard had measured 0.031: 70 of 2,239 treated students.
The 0.40 came from results.positivity_diagnostics.tail_fraction_measured,
which held the generated analysis code's own pooled fraction (0.397), while
the reconcile step put the guard's sentence -- "fraction of treated discarded
by the ATT common-support rule" -- beside it as tail_fraction_meaning. The
step overlaid the meaning and left the value.

The reconcile step now takes tail_fraction_measured from the guard record
too. The generated code's own record is kept, as written, under
positivity_diagnostics_analyst.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.orchestrator import _reconcile_positivity_diagnostics  # noqa: E402

HO_CAU_R2 = ROOT / "output" / "p1j_r2_ho_cau_apmath_college_r1"
MEANING = (
    "fraction of treated discarded by the ATT common-support rule "
    "(informational; not an abort threshold)"
)

#: The shape of round 2's ho_cau records: the generated code's own pooled
#: fraction under the guard's field name, and the guard's own measurement.
ANALYST = {
    "ps_min": 0.0002, "ps_max": 0.992, "trim_thresholds": [0.05, 0.95],
    "n_trimmed": 98, "extreme_tail_fraction": 0.4002,
    "tail_fraction_measured": 0.3966761691029296,
    "n_rows_restricted": 16389, "decision": "pass",
}
GUARD = {
    "schema": "causal-positivity-record", "estimand": "ATT", "decision": "pass",
    "abort_reason": None,
    "tail_fraction_measured": 70 / 2239,
    "tail_fraction_meaning": MEANING,
    "n_treated_pre_discard": 2239, "n_treated_used": 2169, "n_control_used": 10845,
    "n_discarded_outside_control_support": 70,
    "discard_rule": "treated students with propensity > 0.95 or above the largest"
                    " control propensity are discarded",
    "restricted_population": {
        "estimand": "ATT", "n_treated_pre_discard": 2239,
        "n_discarded_off_support": 70, "n_treated_used": 2169,
        "n_control_used": 10845, "n_rows_pre_discard": 13084,
        "n_rows_restricted": 13014,
    },
}


def _copy(value):
    return json.loads(json.dumps(value))


def _reconciled(analyst: dict | None = None, guard: dict | None = None) -> dict:
    results = {"positivity_diagnostics": _copy(ANALYST if analyst is None else analyst)}
    return _reconcile_positivity_diagnostics(results, _copy(GUARD if guard is None else guard))


def test_the_value_is_the_one_its_meaning_describes() -> None:
    out = _reconciled()["positivity_diagnostics"]
    assert out["tail_fraction_meaning"] == MEANING
    assert out["tail_fraction_measured"] == pytest.approx(70 / 2239)
    # The value agrees with the counts the same record carries.
    population = out["restricted_population"]
    assert out["tail_fraction_measured"] == pytest.approx(
        population["n_discarded_off_support"] / population["n_treated_pre_discard"]
    )
    assert out["tail_fraction_measured"] == pytest.approx(out["extreme_tail_fraction"])


def test_the_generated_codes_own_value_is_kept_as_written() -> None:
    results = _reconciled()
    assert results["positivity_diagnostics_analyst"] == ANALYST
    assert results["positivity_diagnostics_analyst"]["tail_fraction_measured"] == (
        pytest.approx(0.3966761691029296)
    )
    # The keys other consumers read from the generated record are untouched.
    out = results["positivity_diagnostics"]
    for key in ("ps_min", "ps_max", "trim_thresholds", "n_trimmed", "n_rows_restricted"):
        assert out[key] == ANALYST[key]


def test_a_record_without_the_field_gets_the_guards_value() -> None:
    analyst = {key: value for key, value in ANALYST.items()
               if key != "tail_fraction_measured"}
    out = _reconciled(analyst)["positivity_diagnostics"]
    assert out["tail_fraction_measured"] == pytest.approx(70 / 2239)


def test_the_step_is_still_idempotent() -> None:
    results = _reconciled()
    first = _copy(results)
    again = _reconcile_positivity_diagnostics(results, _copy(GUARD))
    assert again == first


def test_a_guard_abort_still_changes_nothing() -> None:
    guard = dict(GUARD, decision="abort", abort_reason="too few treated in support")
    results = {"positivity_diagnostics": _copy(ANALYST)}
    before = _copy(results)
    assert _reconcile_positivity_diagnostics(results, guard) == before


@pytest.mark.parametrize("bad", [None, "0.03", True, [0.03]])
def test_a_guard_record_without_a_number_leaves_the_field_as_it_was(bad) -> None:
    guard = dict(GUARD, tail_fraction_measured=bad)
    out = _reconciled(guard=guard)["positivity_diagnostics"]
    assert out["tail_fraction_measured"] == pytest.approx(0.3966761691029296)


def test_a_zero_fraction_from_the_guard_is_a_number_too() -> None:
    guard = dict(GUARD, tail_fraction_measured=0.0)
    out = _reconciled(guard=guard)["positivity_diagnostics"]
    assert out["tail_fraction_measured"] == 0.0


def test_the_recorded_round_2_ho_cau_run_reconciles_to_the_guards_fraction() -> None:
    """The recorded run's own files (read only, never written)."""
    if not (HO_CAU_R2 / "causal_positivity.json").is_file():
        pytest.skip("the round-2 ho_cau recorded cell is absent")
    recorded = json.loads((HO_CAU_R2 / "results.json").read_text(encoding="utf-8"))
    guard = json.loads((HO_CAU_R2 / "causal_positivity.json").read_text(encoding="utf-8"))
    assert guard["decision"] == "pass"
    assert guard["n_discarded_outside_control_support"] == 70
    assert guard["n_treated_pre_discard"] == 2239
    # What the run recorded: the generated code's value beside the guard's meaning.
    was = recorded["positivity_diagnostics"]
    assert was["tail_fraction_measured"] == pytest.approx(0.3967, abs=5e-5)
    assert was["tail_fraction_meaning"] == guard["tail_fraction_meaning"]
    # The same step on the run's saved generated record, as it runs now.
    results = {"positivity_diagnostics": _copy(recorded["positivity_diagnostics_analyst"])}
    out = _reconcile_positivity_diagnostics(results, guard)["positivity_diagnostics"]
    assert out["tail_fraction_measured"] == pytest.approx(70 / 2239)
    assert out["tail_fraction_measured"] == pytest.approx(0.0313, abs=5e-5)
    assert results["positivity_diagnostics_analyst"]["tail_fraction_measured"] == (
        pytest.approx(0.3967, abs=5e-5)
    )
