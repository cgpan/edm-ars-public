"""Phase 1i round-3 follow-up #5(b): deterministically reconcile the
Analysis-level positivity diagnostics with the Q46 guard record.

The generated Analyst code writes its own pooled results["positivity_diagnostics"]
(r3 ho_cau recorded a pooled extreme_tail_fraction of 32.6% and decision
"abort" while the guard -- measuring the ATT's treated population -- PASSED).
The seam (_reconcile_positivity_diagnostics, called from the ANALYZING result
adoption path before the Critic) preserves the Analyst record under
positivity_diagnostics_analyst and overlays the guard-derived estimand-aware
fields. It never acts on a guard abort.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.orchestrator import Orchestrator, _reconcile_positivity_diagnostics

ROOT = Path(__file__).resolve().parents[1]
HO_CAU_R3 = ROOT / "output" / "p1i_smoke_r3_ho_cau_apmath_college_r1"
X4_R3 = ROOT / "output" / "p1i_smoke_r3_x1mtheff_x4college_r1"

ANALYST_RECORD = {
    "ps_min": 0.0005,
    "ps_max": 0.9787,
    "n_trimmed": 5368,
    "trim_thresholds": [0.05, 0.95],
    "extreme_tail_count": 5368,
    "extreme_tail_fraction": 0.325589858676533,
    "decision": "abort",
}

GUARD_PASS = {
    "schema": "causal-positivity-record",
    "estimand": "ATT",
    "decision": "pass",
    "abort_reason": None,
    "tail_fraction_measured": 0.0205,
    "tail_fraction_meaning": (
        "fraction of treated discarded by the ATT common-support rule "
        "(informational; not an abort threshold)"
    ),
    "n_treated_used": 2180,
    "n_control_used": 10838,
    "n_discarded_outside_control_support": 77,
    "discard_rule": (
        "treated students with propensity > 0.95 or above the largest control "
        "propensity 0.974697 are discarded (treated-only common support, Q46 "
        "round 3)"
    ),
    "restricted_population": {
        "estimand": "ATT",
        "n_treated_used": 2180,
        "n_rows_restricted": 13234,
    },
}


def _results() -> dict:
    return {"positivity_diagnostics": json.loads(json.dumps(ANALYST_RECORD))}


class TestPureReconcile:
    def test_a_guard_pass_reconciles_and_preserves_the_analyst_record(self) -> None:
        results = _reconcile_positivity_diagnostics(
            _results(), json.loads(json.dumps(GUARD_PASS))
        )
        reconciled = results["positivity_diagnostics"]
        assert reconciled["source"] == "q46_estimand_aware_guard"
        assert reconciled["estimand"] == "ATT"
        assert reconciled["decision"] == "pass"
        assert reconciled["guard_decision"] == "pass"
        assert reconciled["analyst_decision"] == "abort"
        assert reconciled["analyst_extreme_tail_fraction"] == pytest.approx(
            0.325589858676533
        )
        assert reconciled["extreme_tail_fraction"] == pytest.approx(0.0205)
        assert reconciled["n_treated_used"] == 2180
        assert reconciled["n_control_used"] == 10838
        assert reconciled["n_discarded_outside_control_support"] == 77
        assert reconciled["restricted_population"] == GUARD_PASS["restricted_population"]
        assert "largest control propensity" in reconciled["discard_rule"]
        # Consumer keys from the Analyst record survive untouched.
        assert reconciled["trim_thresholds"] == [0.05, 0.95]
        assert reconciled["n_trimmed"] == 5368
        assert reconciled["ps_min"] == pytest.approx(0.0005)
        assert reconciled["ps_max"] == pytest.approx(0.9787)
        # The analyst's own record is preserved verbatim under its own key.
        assert results["positivity_diagnostics_analyst"] == ANALYST_RECORD

    def test_the_reconcile_is_idempotent(self) -> None:
        results = _reconcile_positivity_diagnostics(
            _results(), json.loads(json.dumps(GUARD_PASS))
        )
        first = results["positivity_diagnostics"]
        saved = results["positivity_diagnostics_analyst"]
        _reconcile_positivity_diagnostics(results, json.loads(json.dumps(GUARD_PASS)))
        assert results["positivity_diagnostics"] == first
        assert results["positivity_diagnostics_analyst"] == saved

    def test_a_guard_abort_is_never_reconciled(self) -> None:
        results = _results()
        before = json.loads(json.dumps(results))
        abort = dict(GUARD_PASS)
        abort["decision"] = "abort"
        abort["abort_reason"] = "propensity tails above the tier"
        assert _reconcile_positivity_diagnostics(results, abort) == before
        assert "positivity_diagnostics_analyst" not in results
        assert results["positivity_diagnostics"] == ANALYST_RECORD

    def test_a_missing_guard_record_is_a_no_op(self) -> None:
        results = _results()
        before = json.loads(json.dumps(results))
        assert _reconcile_positivity_diagnostics(results, None) == before
        assert _reconcile_positivity_diagnostics(results, {}) == before
        assert "positivity_diagnostics_analyst" not in results


class TestOrchestratorMethod:
    def _orchestrator(self, output_dir: Path, guard: dict | None) -> Orchestrator:
        orch = object.__new__(Orchestrator)
        orch.ctx = SimpleNamespace(
            output_dir=str(output_dir),
            data_report={"positivity_guard": guard} if guard is not None else {},
            errors=[],
        )
        orch.log = []
        orch._log = lambda *args, **kwargs: orch.log.append(" ".join(map(str, args)))
        return orch

    def test_the_method_uses_the_data_report_record(self, tmp_path: Path) -> None:
        orch = self._orchestrator(tmp_path, GUARD_PASS)
        results = orch._reconcile_positivity_diagnostics(_results())
        assert results["positivity_diagnostics"]["source"] == "q46_estimand_aware_guard"
        assert results["positivity_diagnostics"]["decision"] == "pass"

    def test_the_method_falls_back_to_causal_positivity_json(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "causal_positivity.json").write_text(
            json.dumps(GUARD_PASS), encoding="utf-8"
        )
        orch = self._orchestrator(tmp_path, None)
        results = orch._reconcile_positivity_diagnostics(_results())
        assert results["positivity_diagnostics"]["decision"] == "pass"

    def test_the_method_is_a_no_op_without_any_record(self, tmp_path: Path) -> None:
        orch = self._orchestrator(tmp_path, None)
        results = _results()
        before = json.loads(json.dumps(results))
        assert orch._reconcile_positivity_diagnostics(results) == before


class TestRecordedRoundThreeCells:
    def test_the_recorded_ho_cau_r3_pooled_abort_is_reconciled(self) -> None:
        if not (HO_CAU_R3 / "causal_positivity.json").is_file():
            pytest.skip("the round-3 ho_cau recorded cell is absent")
        results = json.loads((HO_CAU_R3 / "results.json").read_text(encoding="utf-8"))
        guard = json.loads(
            (HO_CAU_R3 / "causal_positivity.json").read_text(encoding="utf-8")
        )
        assert guard["decision"] == "pass"
        analyst = json.loads(json.dumps(results.get("positivity_diagnostics")))
        assert analyst and analyst.get("decision") == "abort"
        reconciled = _reconcile_positivity_diagnostics(results, guard)
        out = reconciled["positivity_diagnostics"]
        assert out["source"] == "q46_estimand_aware_guard"
        assert out["decision"] == "pass"
        assert out["analyst_decision"] == "abort"
        assert out["n_treated_used"] == guard["n_treated_used"]
        assert reconciled["positivity_diagnostics_analyst"] == analyst
        assert out["trim_thresholds"] == analyst["trim_thresholds"]
        assert out["n_trimmed"] == analyst["n_trimmed"]

    def test_the_recorded_x4college_r3_guard_abort_is_not_reconciled(self) -> None:
        if not (X4_R3 / "causal_positivity.json").is_file():
            pytest.skip("the round-3 x4college recorded cell is absent")
        guard = json.loads(
            (X4_R3 / "causal_positivity.json").read_text(encoding="utf-8")
        )
        assert guard["decision"] == "abort"
        results = json.loads((X4_R3 / "results.json").read_text(encoding="utf-8"))
        before = json.loads(json.dumps(results))
        assert _reconcile_positivity_diagnostics(results, guard) == before
        assert "positivity_diagnostics_analyst" not in results
