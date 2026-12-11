"""Offline tests for the ordered= parameter on the certified psy_* helpers.

Phase 1e approved revision: ordinal CFA with WLSMV is the primary psychometric
analysis and MLR is a labelled sensitivity. The R helpers already supported an
"ordered" payload; the Python wrappers were the missing link. These tests pin
the wrapper contract without running R (the synthetic R tests are exercised by
scripts/r_preflight.py inside the pinned image).
"""
from __future__ import annotations

import pandas as pd

from src import analysis_helpers, r_bridge

ITEM_COLUMNS = ["S1MTESTS", "S1MTEXTBOOK", "S1MSKILLS"]
MODEL = "F =~ S1MTESTS + S1MTEXTBOOK + S1MSKILLS"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "S1MTESTS": [4, 3, 2, 4, 3],
            "S1MTEXTBOOK": [4, 3, 3, 4, 2],
            "S1MSKILLS": [4, 2, 3, 4, 3],
        }
    )


def _capture(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def fake_run(script_name, payload, timeout_s=600, rscript_path=None):
        calls.append(
            {
                "script": script_name,
                "payload": payload,
                "timeout_s": timeout_s,
            }
        )
        return {"fit": {"cfi": 0.99}, "converged": True, "estimator": "WLSMV"}

    monkeypatch.setattr(r_bridge, "run_r_script", fake_run)
    return calls


# ---------------------------------------------------------------------------
# psy_cfa
# ---------------------------------------------------------------------------


def test_psy_cfa_passes_ordered_items(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    analysis_helpers.psy_cfa(_frame(), MODEL, ordered=ITEM_COLUMNS)
    assert len(calls) == 1
    payload = calls[0]["payload"]
    assert calls[0]["script"] == "cfa_fit.R"
    assert payload["ordered"] == ITEM_COLUMNS
    assert payload["estimator"] == "MLR"  # the labelled numeric sensitivity


def test_psy_cfa_without_ordered_keeps_the_previous_payload(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    analysis_helpers.psy_cfa(_frame(), MODEL)
    payload = calls[0]["payload"]
    assert "ordered" not in payload
    assert payload["model"] == MODEL
    assert payload["estimator"] == "MLR"


def test_psy_cfa_ordered_is_empty_list_safe(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    analysis_helpers.psy_cfa(_frame(), MODEL, ordered=[])
    assert "ordered" not in calls[0]["payload"]


def test_psy_cfa_ordered_names_are_strings(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    analysis_helpers.psy_cfa(_frame(), MODEL, ordered=[c for c in ITEM_COLUMNS])
    assert all(isinstance(name, str) for name in calls[0]["payload"]["ordered"])


# ---------------------------------------------------------------------------
# psy_invariance
# ---------------------------------------------------------------------------


def test_psy_invariance_passes_ordered_items(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    group = pd.Series(["Male", "Female", "Male", "Female", "Male"])
    analysis_helpers.psy_invariance(
        _frame(), group=group, model=MODEL, ordered=ITEM_COLUMNS
    )
    payload = calls[0]["payload"]
    assert calls[0]["script"] == "invariance_ladder.R"
    assert payload["ordered"] == ITEM_COLUMNS
    assert payload["group"] == ["Male", "Female", "Male", "Female", "Male"]


def test_psy_invariance_without_ordered_keeps_the_previous_payload(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    group = pd.Series(["A", "B", "A", "B", "A"])
    analysis_helpers.psy_invariance(_frame(), group=group, model=MODEL)
    assert "ordered" not in calls[0]["payload"]


def test_psy_invariance_still_drops_missing_group_rows(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    group = pd.Series(["A", None, "B", float("nan"), "A"])
    result = analysis_helpers.psy_invariance(_frame(), group=group, model=MODEL)
    payload = calls[0]["payload"]
    assert payload["group"] == ["A", "B", "A"]
    assert result["n_dropped_missing_group"] == 2
    assert result["n_analyzed"] == 3


def test_psy_invariance_needs_two_groups_before_calling_r(monkeypatch) -> None:
    calls = _capture(monkeypatch)
    group = pd.Series(["A", "A", "A", "A", "A"])
    result = analysis_helpers.psy_invariance(_frame(), group=group, model=MODEL)
    assert calls == []
    assert "error" in result
    assert "at least 2" in result["error"]


# ---------------------------------------------------------------------------
# the locked-spec field the Analyst prompt must key on
# ---------------------------------------------------------------------------


def test_documented_trigger_is_the_locked_spec_estimator_plan() -> None:
    # The Analyst/skill text (sent to the Lead) tells the Writer to pass
    # ordered=ITEM_COLUMNS when the locked spec carries
    # estimator_plan.ordinal_items: true. Both psychometric specs do.
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parents[1] / "runs" / "fixtures"
    for name in (
        "spec_psy_hsls_matheff_invariance.json",
        "spec_psy_els_mathse_calibration.json",
    ):
        spec = json.loads((fixtures / name).read_text())
        plan = spec.get("estimator_plan") or {}
        assert plan.get("ordinal_items") is True, name
        assert plan.get("primary") == "WLSMV", name
