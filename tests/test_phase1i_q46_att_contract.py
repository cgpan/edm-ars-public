"""Phase 1i round-3 Q46 ATT contract: discard-not-abort + estimand-aware prompts.

Lead-approved supersession (round 3): an ATT no longer aborts on the >10%
treated extreme-tail fraction. The guard discards the treated-only off-support
rows (union: propensity > .95 OR above the largest control propensity), records
the restricted population/n, and aborts only below the 500/arm floor or with no
treated/control retained. ATE/full-population is unchanged. The Analyst prompt
must consume the guard record (never pool arms for an ATT), and the ANALYZING
seam reconciles the Analyst pooled record under positivity_diagnostics_analyst.

Every recorded-cell test COPIES the frozen cell artifacts to tmp first; the
frozen output/p1i_* files are never written.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import causal_data_contract as cdc  # noqa: E402
from src.agents.analyst import positivity_guard_contract_block  # noqa: E402
from src.orchestrator import Orchestrator, _reconcile_positivity_diagnostics  # noqa: E402

X4COLLEGE_R3 = ROOT / "output" / "p1i_smoke_r3_x1mtheff_x4college_r1"
HO_CAU_R3 = ROOT / "output" / "p1i_smoke_r3_ho_cau_apmath_college_r1"
HO_CAU_R2 = ROOT / "output" / "p1i_smoke_r2_ho_cau_apmath_college_r1"
X1MTHEFF_ITR_R3 = ROOT / "output" / "p1i_smoke_r3_x1mtheff_itr_r1"
HO_ITR_R2 = ROOT / "output" / "p1i_smoke_r2_ho_itr_apmath_college_r1"
#: The round-4 causal cells the revision-adoption bypass affected (frozen).
HO_ITR_R4 = ROOT / "output" / "p1i_smoke_r4_ho_itr_apmath_college_r1"
HO_CAU_R4 = ROOT / "output" / "p1i_smoke_r4_ho_cau_apmath_college_r1"
X4COLLEGE_R4 = ROOT / "output" / "p1i_smoke_r4_x1mtheff_x4college_r1"
X1MTHEFF_ITR_R4 = ROOT / "output" / "p1i_smoke_r4_x1mtheff_itr_r1"


def _copy_cell(train_cell: Path, tmp_path: Path) -> Path:
    if not (train_cell / "train_X.csv").is_file():
        pytest.skip("the recorded cell is absent: " + str(train_cell))
    run_dir = tmp_path / train_cell.name
    run_dir.mkdir()
    for name in ("train_X.csv", "research_spec.json"):
        shutil.copy(train_cell / name, run_dir / name)
    return run_dir


def _assess(run_dir: Path) -> dict:
    spec = json.loads((run_dir / "research_spec.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(run_dir / "train_X.csv")
    treatment = cdc._resolve_treatment_column(list(frame.columns), spec)
    return cdc.assess_causal_positivity(frame, treatment, spec)


# ---------------------------------------------------------------------------
# Spec/estimand declarations (the guard measures the declared population)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell,expected_estimand,expected_cs",
    [
        (X4COLLEGE_R3, "ATT", False),
        (HO_CAU_R3, "ATT", True),
        (X1MTHEFF_ITR_R3, "ATE", False),
        (HO_ITR_R2, "ATE", False),
    ],
)
def test_recorded_cells_resolve_to_the_expected_estimand(
    cell: Path, expected_estimand: str, expected_cs: bool, tmp_path: Path,
) -> None:
    if not (cell / "research_spec.json").is_file():
        pytest.skip("the recorded cell is absent: " + str(cell))
    spec = json.loads((cell / "research_spec.json").read_text(encoding="utf-8"))
    resolved = cdc.resolve_positivity_spec(spec)
    assert resolved["estimand"] == expected_estimand
    assert resolved["common_support_restriction"] is expected_cs


# ---------------------------------------------------------------------------
# Independent replay: patched production guard on COPIES of the final cells
# ---------------------------------------------------------------------------


def test_x4college_r3_att_is_trimmed_not_aborted(tmp_path: Path) -> None:
    record = _assess(_copy_cell(X4COLLEGE_R3, tmp_path))
    assert record["estimand"] == "ATT"
    assert record["decision"] == "pass"
    assert record["abort_reason"] is None
    assert record["n_rows"] == 11249
    assert record["n_treated"] == 6703
    assert record["n_control"] == 4546
    assert record["n_treated_above_0_95"] == 679
    assert record["n_treated_above_max_control"] == 98
    assert record["max_control_propensity"] == pytest.approx(0.9799507501752889)
    assert record["n_discarded_outside_control_support"] == 679
    assert record["n_treated_used"] == 6024
    assert record["n_control_used"] == 4546
    assert record["n_rows_restricted"] == 10570
    assert record["common_support_restriction"] is True
    assert record["common_support_source"] == "Q46 ATT default (treated-only common support)"
    assert record["tail_fraction_measured"] == pytest.approx(679 / 6703)
    assert "not an abort threshold" in record["tail_fraction_meaning"]
    population = record["restricted_population"]
    assert population["estimand"] == "ATT"
    assert population["n_treated_pre_discard"] == 6703
    assert population["n_discarded_off_support"] == 679
    assert population["n_treated_used"] == 6024
    assert population["n_control_used"] == 4546
    assert population["n_rows_pre_discard"] == 11249
    assert population["n_rows_restricted"] == 10570
    assert population["tail_high"] == 0.95


def test_ho_cau_r3_final_frame_is_trimmed_not_aborted(tmp_path: Path) -> None:
    record = _assess(_copy_cell(HO_CAU_R3, tmp_path))
    assert record["estimand"] == "ATT"
    assert record["decision"] == "pass"
    assert record["n_treated"] == 2278
    assert record["n_control"] == 10863
    assert record["n_treated_above_0_95"] == 58
    assert record["n_treated_above_max_control"] == 19
    assert record["n_discarded_outside_control_support"] == 58
    assert record["n_treated_used"] == 2220
    assert record["n_rows"] == 13141
    assert record["n_rows_restricted"] == 13083
    # The declared prose common-support restriction remains the recorded source.
    assert record["common_support_source"] == "spec.additional_constraints"


def test_ho_cau_r2_frame_is_trimmed_not_aborted(tmp_path: Path) -> None:
    record = _assess(_copy_cell(HO_CAU_R2, tmp_path))
    assert record["estimand"] == "ATT"
    assert record["decision"] == "pass"
    assert record["n_treated"] == 2309
    assert record["n_treated_above_0_95"] == 79
    assert record["n_treated_above_max_control"] == 23
    assert record["n_discarded_outside_control_support"] == 79
    assert record["n_treated_used"] == 2230
    assert record["n_rows"] == 13311
    assert record["n_rows_restricted"] == 13232


@pytest.mark.parametrize("cell", [X1MTHEFF_ITR_R3, HO_ITR_R2])
def test_ate_cells_keep_the_full_population_shape(cell: Path, tmp_path: Path) -> None:
    record = _assess(_copy_cell(cell, tmp_path))
    assert record["estimand"] == "ATE"
    assert record["decision"] == "pass"
    assert record["restricted_population"] is None
    assert record["discard_rule"] is None
    assert record["n_discarded_outside_control_support"] == 0
    assert record["n_treated_used"] == record["n_treated"]


# ---------------------------------------------------------------------------
# Analyst prompt block: consume the guard record, never pool arms for an ATT
# ---------------------------------------------------------------------------


def _guard(**overrides) -> dict:
    record = {
        "decision": "pass",
        "estimand": "ATT",
        "n_treated_used": 6024,
        "n_control_used": 4546,
        "n_discarded_outside_control_support": 679,
        "tail_fraction_measured": 679 / 6703,
        "tail_fraction_meaning": "fraction of treated discarded by the ATT common-support rule",
        "restricted_population": {"estimand": "ATT", "n_treated_used": 6024},
        "discard_rule": "treated with propensity > .95 or above the largest control propensity",
    }
    record.update(overrides)
    return record


def test_prompt_block_att_consumes_the_guard_and_forbids_pooled_abort() -> None:
    block = positivity_guard_contract_block(
        {"positivity_guard": _guard()}, {"task_type": "causal_soo"}
    )
    assert "POSITIVITY GUARD" in block
    assert "q46_estimand_aware_guard" in block
    assert "guard PASSED" in block
    assert "6024 treated students; discarded 679" in block
    assert "NEVER write" in block and "abort" in block
    assert "pooled treated+control tail fraction" in block
    assert "positivity_diagnostics_analyst" in block


def test_prompt_block_ate_keeps_the_historical_schema() -> None:
    block = positivity_guard_contract_block(
        {"positivity_guard": _guard(estimand="ATE")}, {"task_type": "causal_itr"}
    )
    assert "ATE/full-population" in block
    assert "discarded the treated-only off-support rows" not in block
    assert "abort rule is unchanged" in block


def test_prompt_block_without_guard_is_labelled_analyst_pooled() -> None:
    block = positivity_guard_contract_block({}, {"task_type": "causal_soo"})
    assert "analyst_pooled" in block
    assert "do NOT claim the guard passed" in block


def test_prompt_block_is_absent_for_non_causal_tasks() -> None:
    assert positivity_guard_contract_block({}, {"task_type": "prediction"}) == ""


# ---------------------------------------------------------------------------
# ANALYZING-seam reconcile (pure function; the method resolves the record)
# ---------------------------------------------------------------------------


def _recorded_r3_ho_cau_results() -> dict:
    path = HO_CAU_R3 / "results.json"
    if not path.is_file():
        pytest.skip("the recorded round-3 ho_cau cell is absent")
    return json.loads(path.read_text(encoding="utf-8"))


def test_reconcile_preserves_the_analyst_record_and_overlays_the_guard(
    tmp_path: Path,
) -> None:
    results = _recorded_r3_ho_cau_results()
    analyst_record = results.get("positivity_diagnostics")
    assert isinstance(analyst_record, dict)
    # The recorded pre-patch Analyst diagnostic is the pooled one (it says abort).
    assert analyst_record.get("decision") == "abort"
    assert analyst_record.get("extreme_tail_fraction") > 0.30
    guard = _assess(_copy_cell(HO_CAU_R3, tmp_path))
    assert guard["decision"] == "pass"
    reconciled = _reconcile_positivity_diagnostics(results, guard)
    diag = reconciled["positivity_diagnostics"]
    assert diag["source"] == "q46_estimand_aware_guard"
    assert diag["estimand"] == "ATT"
    assert diag["decision"] == "pass"
    assert diag["guard_decision"] == "pass"
    assert diag["analyst_decision"] == "abort"
    assert diag["analyst_extreme_tail_fraction"] == analyst_record["extreme_tail_fraction"]
    assert diag["extreme_tail_fraction"] == pytest.approx(guard["tail_fraction_measured"])
    assert diag["restricted_population"] == guard["restricted_population"]
    assert diag["n_treated_used"] == guard["n_treated_used"]
    assert diag["n_control_used"] == guard["n_control_used"]
    assert diag["n_discarded_outside_control_support"] == guard["n_discarded_outside_control_support"]
    assert diag["discard_rule"] == guard["discard_rule"]
    # Consumer keys the Analyst computed are preserved untouched.
    for key in ("trim_thresholds", "n_trimmed", "n_after_trim", "ps_min", "ps_max"):
        if key in analyst_record:
            assert diag[key] == analyst_record[key]
    # The Analyst own record is preserved verbatim under its own key.
    assert reconciled["positivity_diagnostics_analyst"] == analyst_record
    # Idempotent: a second call is identical.
    again = _reconcile_positivity_diagnostics(
        json.loads(json.dumps(reconciled)), guard
    )
    assert again == reconciled


def test_reconcile_is_a_no_op_on_a_guard_abort(tmp_path: Path) -> None:
    results = _recorded_r3_ho_cau_results()
    before = json.loads(json.dumps(results))
    abort = _assess(_copy_cell(HO_CAU_R3, tmp_path))
    abort = dict(abort, decision="abort", abort_reason="positivity violation")
    out = _reconcile_positivity_diagnostics(results, abort)
    assert out == before
    assert "positivity_diagnostics_analyst" not in out

# ---------------------------------------------------------------------------
# Revision-adoption seam (round-4 gap): every adopted Analyst result must run
# the same canonicalisers as the ANALYZING seam. The round-4 ho_itr/ho_cau
# released cells bypassed this when the revision cycle re-ran the Analyst.
# ---------------------------------------------------------------------------


def _stub_orchestrator(output_dir: Path, guard: dict):
    from types import SimpleNamespace

    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        data_report={"positivity_guard": json.loads(json.dumps(guard))},
        output_dir=str(output_dir),
        errors=[],
        log=[],
    )
    return orch


@pytest.mark.parametrize("cell", [HO_ITR_R4, HO_CAU_R4, X4COLLEGE_R4])
def test_canonicalise_analysis_result_reconciles_revision_shaped_results(
    cell: Path, tmp_path: Path,
) -> None:
    if not (cell / "results.json").is_file() or not (cell / "causal_positivity.json").is_file():
        pytest.skip("the recorded round-4 cell is absent: " + str(cell))
    results = json.loads((cell / "results.json").read_text(encoding="utf-8"))
    guard = json.loads((cell / "causal_positivity.json").read_text(encoding="utf-8"))
    assert guard.get("decision") == "pass" and not guard.get("abort_reason")
    orch = _stub_orchestrator(tmp_path, guard)
    out = orch._canonicalise_analysis_result(json.loads(json.dumps(results)))
    diag = out["positivity_diagnostics"]
    assert diag["source"] == "q46_estimand_aware_guard"
    assert diag["decision"] == "pass"
    assert diag["guard_decision"] == "pass"
    assert "positivity_diagnostics_analyst" in out
    assert diag["extreme_tail_fraction"] == pytest.approx(guard["tail_fraction_measured"])
    if guard.get("estimand") == "ATT":
        assert diag["restricted_population"] == guard["restricted_population"]
        assert diag["n_treated_used"] == guard["n_treated_used"]
    # Idempotent: a second adoption of the same shape is a no-op.
    again = orch._canonicalise_analysis_result(json.loads(json.dumps(out)))
    assert json.dumps(again, sort_keys=True, default=str) == json.dumps(out, sort_keys=True, default=str)


def test_canonicalise_analysis_result_is_a_no_op_on_a_guard_abort(
    tmp_path: Path,
) -> None:
    if not (X1MTHEFF_ITR_R4 / "results.json").is_file():
        pytest.skip("the recorded round-4 x1mtheff_itr cell is absent")
    results = json.loads((X1MTHEFF_ITR_R4 / "results.json").read_text(encoding="utf-8"))
    guard = json.loads((X1MTHEFF_ITR_R4 / "causal_positivity.json").read_text(encoding="utf-8"))
    assert guard.get("decision") == "abort"
    before_diag = json.loads(json.dumps(results.get("positivity_diagnostics")))
    orch = _stub_orchestrator(tmp_path, guard)
    out = orch._canonicalise_analysis_result(json.loads(json.dumps(results)))
    # The other canonicalisers may still normalise unrelated blocks (e.g. the
    # ITR contract); the Q46 reconcile itself must be a strict no-op on abort.
    assert out.get("positivity_diagnostics") == before_diag
    assert "positivity_diagnostics_analyst" not in out


def test_adopt_analysis_result_persists_the_canonical_record_once(
    tmp_path: Path,
) -> None:
    if not (HO_ITR_R4 / "results.json").is_file():
        pytest.skip("the recorded round-4 ho_itr cell is absent")
    results = json.loads((HO_ITR_R4 / "results.json").read_text(encoding="utf-8"))
    guard = json.loads((HO_ITR_R4 / "causal_positivity.json").read_text(encoding="utf-8"))
    run_dir = tmp_path / "cell"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    orch = _stub_orchestrator(run_dir, guard)
    out = orch._adopt_analysis_result(json.loads(json.dumps(results)))
    stored = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert orch.ctx.results_object is out
    assert stored["positivity_diagnostics"]["source"] == "q46_estimand_aware_guard"
    assert stored["positivity_diagnostics"]["decision"] == "pass"
    assert stored["positivity_diagnostics_analyst"] == out["positivity_diagnostics_analyst"]
