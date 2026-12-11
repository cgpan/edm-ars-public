"""Round-5 adoption seam: every Analyst adoption runs the analysis contracts.

Round-4 evidence (frozen): the generic revision branch assigned the raw Analyst
result, bypassing calibration -> ITR contract -> DIF-n -> Q46 reconcile. r4
ho_itr kept a pooled ABORT positivity diagnostic after the guard PASSED, and
r4 ho_cau had the guard-derived record but no positivity_diagnostics_analyst.
The fix routes every Analyst adoption through _adopt_analysis_result.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]


def _stub_orchestrator(tmp_path: Path, calls: list, persist: MagicMock) -> Orchestrator:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        data_report={},
        errors=[],
        results_object=None,
    )
    orchestrator.log = []
    orchestrator._log = lambda *args, **kwargs: orchestrator.log.append(
        " ".join(str(arg) for arg in args)
    )

    def _recorder(name: str):
        def _record(value):
            calls.append((name, value))
            return value

        return _record

    def _engine(value, resumed=False):
        calls.append(("engine", value))
        calls.append(("engine_resumed", resumed))
        return value

    orchestrator._run_analysis_engine = _engine
    orchestrator._flag_engine_method_disagreements = _recorder("method_disagreements")
    orchestrator._adopt_computed_prediction_metrics = _recorder("per_model_metrics")
    orchestrator._sync_canonical_after_adoption = _recorder("canonical_sync")
    orchestrator._check_reverse_coding = _recorder("reverse_coding")
    orchestrator._apply_decisions = _recorder("decisions")
    orchestrator._canonicalise_probability_calibration = _recorder("calibration")
    orchestrator._name_decision_thresholds = _recorder("thresholds")
    orchestrator._ensure_itr_contract = _recorder("itr")
    orchestrator._ensure_dif_n_consistent = _recorder("dif")
    orchestrator._ensure_measurement_rules = _recorder("measurement_rules")
    orchestrator._flag_estimator_se_anomalies = _recorder("se_anomalies")
    orchestrator._reconcile_positivity_diagnostics = _recorder("reconcile")
    orchestrator._persist_results_object = persist
    return orchestrator


def test_adoption_canonicalises_in_order_assigns_and_persists_once(tmp_path: Path) -> None:
    calls: list = []
    persist = MagicMock()
    orchestrator = _stub_orchestrator(tmp_path, calls, persist)
    payload = {"best_model": "stacking_ensemble"}
    adopted = orchestrator._adopt_analysis_result(payload)
    assert adopted == payload
    assert [name for name, _value in calls] == [
        "engine",
        "engine_resumed",
        "method_disagreements",
        "per_model_metrics",
        "calibration",
        # Phase 1j batch 47: the two decision thresholds are named right after
        # the calibration block is made canonical.
        "thresholds",
        "itr",
        "dif",
        "measurement_rules",
        "se_anomalies",
        "reconcile",
        "reverse_coding",
        "decisions",
        "canonical_sync",
    ]
    assert dict(calls)["engine_resumed"] is False
    assert orchestrator.ctx.results_object == payload
    assert persist.call_count == 1


def test_the_resume_path_tells_the_engine_it_is_a_resume(tmp_path: Path) -> None:
    calls: list = []
    persist = MagicMock()
    orchestrator = _stub_orchestrator(tmp_path, calls, persist)
    orchestrator._adopt_analysis_result({"estimates": {}}, resumed=True)
    assert dict(calls)["engine_resumed"] is True
    assert "decisions" not in dict(calls)  # a resumed run keeps its recorded decisions
    source = (ROOT / "src" / "orchestrator.py").read_text(encoding="utf-8")
    assert "self._adopt_analysis_result(self.ctx.results_object, resumed=True)" in source


def test_non_dict_results_pass_through_without_contracts(tmp_path: Path) -> None:
    calls: list = []
    persist = MagicMock()
    orchestrator = _stub_orchestrator(tmp_path, calls, persist)
    assert orchestrator._canonicalise_analysis_result("raw-analyst-output") == (
        "raw-analyst-output"
    )
    assert calls == []
    assert persist.call_count == 0


def test_source_pins_every_analyst_adoption_to_the_helper() -> None:
    source = (ROOT / "src" / "orchestrator.py").read_text(encoding="utf-8")
    # Five adoption sites: the ANALYZING result, the round-four targeted
    # primary-estimate retry, the display-retry adoption, the revision cycle
    # and (the fix trial, after run 6) the declared-primary retry.
    # The raw assignment and contract sequence live only in the helper (so the
    # retried result also gets the engine's estimates before it is re-checked).
    assert source.count("result = self._adopt_analysis_result(result)") == 2
    assert source.count("result = self._adopt_analysis_result(retried)") == 3
    assert source.count("result = self._adopt_analysis_result(") == 5
    assert source.count("self.ctx.results_object = result") == 1
    assert source.count("self._flag_engine_method_disagreements(result)") == 1
    assert source.count("self._adopt_computed_prediction_metrics(result)") == 1
    assert source.count("self._sync_canonical_after_adoption(result)") == 1
    assert source.count("self._canonicalise_probability_calibration(result)") == 1
    assert source.count("self._name_decision_thresholds(result)") == 1
    assert source.count("self._ensure_itr_contract(result)") == 1
    assert source.count("self._ensure_dif_n_consistent(result)") == 1
    assert source.count("self._ensure_measurement_rules(result)") == 1
    assert source.count("self._flag_estimator_se_anomalies(result)") == 1
    assert 'elif agent_name == "Analyst":' in source
    assert "            result = self._adopt_analysis_result(result)" in source
