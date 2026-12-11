"""Phase 1i round-1 fix: canonical probability calibration at the two seams.

Round-1 ho_pred/critic issue analysis_review.0.calibration_block_confusion:
the generated analysis wrote the RAW block into results["calibration"]
(model null) while the calibrated block sat under
results["probability_calibration"]["calibration_record"], so the Writer
reported the model as worse than a constant.

The single producer is analysis_helpers.ensure_canonical_calibration
(spec-freezer). These tests pin the two production seams that call it:

* src/orchestrator.py::_canonicalise_probability_calibration (ANALYZING, right
  after the Analyst result is adopted) followed by _persist_results_object;
* src/finalize.py::_load_artifacts (idempotent second call, results.json
  rewritten when it changes).

The pre-fix shape is built from the RECORDED round-1 ho_pred results: the cell
now carries the canonical calibrated block, and its recorded
results["calibration"]["raw"] is the old anonymous block; moving those two
objects back produces exactly the recorded pre-fix shape without typing any
number.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.finalize import _load_artifacts
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]

RECORDED = [
    ROOT / "output" / "p1i_smoke_r1_ho_pred_college_application_r1" / "results.json",
    ROOT / "output" / "p1i_smoke_r1_paired_prediction_dropout_r1" / "results.json",
]


class _StubOrchestrator(Orchestrator):
    """Only the calibration seam and the results writer."""

    def __init__(self, output_dir: str) -> None:  # noqa: D107 - test stub
        self.ctx = SimpleNamespace(output_dir=output_dir, results_object={})
        self.log_lines: list[str] = []

    def _log(self, *args, **kwargs) -> None:  # noqa: D102 - test stub
        self.log_lines.append(" ".join(str(arg) for arg in args))


def _recorded_results(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pre_fix_shape(recorded: dict) -> dict:
    """Recorded raw block back in the canonical key; calibrated nested.

    The round-1 cell records the calibrated canonical block and, under
    calibration["raw"], the anonymous block the pre-fix analysis wrote into the
    canonical key. Swapping them reproduces the recorded pre-fix shape.
    """
    results = copy.deepcopy(recorded)
    canonical = results.get("calibration") or {}
    raw = copy.deepcopy(canonical.get("raw") or {})
    if not raw or not raw.get("brier"):
        pytest.skip("recorded cell has no raw block to rebuild the pre-fix shape")
    raw["prediction_scale"] = "raw"
    raw["model"] = None
    calibrated = copy.deepcopy(canonical)
    calibrated.pop("raw", None)
    calibrated["prediction_scale"] = "calibrated"
    results["calibration"] = raw
    probability = results.setdefault("probability_calibration", {})
    probability["calibration_record"] = calibrated
    return results


@pytest.fixture(scope="module")
def recorded_ho_pred() -> dict:
    if not RECORDED[0].is_file():
        pytest.skip("the round-1 recorded cells are not in this checkout")
    return _recorded_results(RECORDED[0])


class TestOrchestratorAnalyzingSeam:
    def test_the_raw_canonical_block_is_promoted_and_persisted(
        self, tmp_path: Path, recorded_ho_pred: dict
    ) -> None:
        recorded = _pre_fix_shape(recorded_ho_pred)
        raw_brier = recorded["calibration"]["brier"]
        calibrated_brier = recorded["probability_calibration"][
            "calibration_record"
        ]["brier"]
        (tmp_path / "results.json").write_text(
            json.dumps(recorded), encoding="utf-8"
        )
        stub = _StubOrchestrator(str(tmp_path))
        result = stub._canonicalise_probability_calibration(recorded)
        stub.ctx.results_object = result
        stub._persist_results_object()

        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        calibration = stored["calibration"]
        assert calibration["prediction_scale"] == "calibrated"
        assert calibration.get("model")
        assert calibration["brier"] == pytest.approx(calibrated_brier)
        assert (calibration.get("raw") or {})["brier"] == pytest.approx(raw_brier)
        assert calibration["raw"]["prediction_scale"] == "raw"

    def test_a_second_call_on_the_canonical_result_changes_nothing(
        self, tmp_path: Path, recorded_ho_pred: dict
    ) -> None:
        recorded = _pre_fix_shape(recorded_ho_pred)
        (tmp_path / "results.json").write_text(json.dumps(recorded), encoding="utf-8")
        stub = _StubOrchestrator(str(tmp_path))
        first = stub._canonicalise_probability_calibration(recorded)
        before = json.dumps(first, sort_keys=True)
        second = stub._canonicalise_probability_calibration(first)
        assert json.dumps(second, sort_keys=True) == before


class TestFinalizeLoadArtifactsSeam:
    def test_finalize_promotes_and_rewrites_the_recorded_artifacts(
        self, tmp_path: Path, recorded_ho_pred: dict
    ) -> None:
        recorded = _pre_fix_shape(recorded_ho_pred)
        raw_brier = recorded["calibration"]["brier"]
        calibrated_brier = recorded["probability_calibration"][
            "calibration_record"
        ]["brier"]
        (tmp_path / "results.json").write_text(
            json.dumps(recorded), encoding="utf-8"
        )
        ctx = SimpleNamespace(results_object=None, data_report=None, errors=[])
        results, _data_report = _load_artifacts(ctx, str(tmp_path))
        calibration = results["calibration"]
        assert calibration["prediction_scale"] == "calibrated"
        assert calibration.get("model")
        assert calibration["brier"] == pytest.approx(calibrated_brier)
        assert (calibration.get("raw") or {})["brier"] == pytest.approx(raw_brier)
        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        assert stored["calibration"]["prediction_scale"] == "calibrated"
        assert ctx.errors == []

    def test_finalize_second_call_is_a_no_op(
        self, tmp_path: Path, recorded_ho_pred: dict
    ) -> None:
        recorded = _pre_fix_shape(recorded_ho_pred)
        (tmp_path / "results.json").write_text(json.dumps(recorded), encoding="utf-8")
        ctx = SimpleNamespace(results_object=None, data_report=None, errors=[])
        first, _ = _load_artifacts(ctx, str(tmp_path))
        before = json.dumps(first, sort_keys=True)
        second, _ = _load_artifacts(ctx, str(tmp_path))
        assert json.dumps(second, sort_keys=True) == before
        assert ctx.errors == []


class TestRecordedCellsAreCanonical:
    @pytest.mark.parametrize(
        "path", RECORDED, ids=[p.parent.name for p in RECORDED]
    )
    def test_the_recorded_release_shape_is_calibrated_and_stable_after_the_labels(
        self, path: Path
    ) -> None:
        if not path.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        results = _recorded_results(path)
        calibration = results.get("calibration") or {}
        assert calibration.get("prediction_scale") == "calibrated"
        assert calibration.get("model")
        from src.analysis_helpers import ensure_canonical_calibration

        # The first call on an already-canonical block may only add the
        # deterministic source labels (model_source, raw.calibration_source,
        # raw.model=None); the second call must change nothing.
        ensure_canonical_calibration(results)
        calibration = results["calibration"]
        assert calibration["prediction_scale"] == "calibrated"
        assert calibration["model"]
        assert (calibration.get("raw") or {})["prediction_scale"] == "raw"
        stable = json.dumps(results, sort_keys=True)
        ensure_canonical_calibration(results)
        assert json.dumps(results, sort_keys=True) == stable

# ---------------------------------------------------------------------------
# Phase 1i round-3: the DIF analysed-n guard at both seams (spec-freezer's
# producer), on the recorded round-2 psy_hsls cell that printed 7,977 vs 7,694.
# ---------------------------------------------------------------------------

PSY_HSL_R2 = ROOT / "output" / "p1i_smoke_r2_psy_hsls_matheff_invariance_r1"


class _DifStubOrchestrator(Orchestrator):
    def __init__(self, output_dir: str) -> None:  # noqa: D107 - test stub
        self.ctx = SimpleNamespace(output_dir=output_dir, results_object={})
        self.log_lines: list[str] = []

    def _log(self, *args, **kwargs) -> None:  # noqa: D102 - test stub
        self.log_lines.append(" ".join(str(arg) for arg in args))


def _recorded_psy_hsls_results() -> dict:
    if not (PSY_HSL_R2 / "results.json").is_file():
        pytest.skip("the round-2 recorded cell is not in this checkout")
    return json.loads((PSY_HSL_R2 / "results.json").read_text(encoding="utf-8"))


class TestDifNAnalysedCountSeam:
    def test_the_recorded_block_starts_at_the_wrong_n(self) -> None:
        from src.analysis_helpers import dif_analysed_n

        results = _recorded_psy_hsls_results()
        block = results["measurement_results"]["P5_dif"]["X1SESQ5"]
        assert block["n"] == 7977
        # The analysed n is the sum of the recorded NON-MISSING group counts
        # (the middle quintiles are recorded as the 'nan' group and excluded).
        assert block["groups"]["nan"] == 10778
        assert dif_analysed_n(block) == 7694
        assert block["n"] != 7694

    def test_the_orchestrator_seam_corrects_and_persists(
        self, tmp_path: Path
    ) -> None:
        results = _recorded_psy_hsls_results()
        (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
        stub = _DifStubOrchestrator(str(tmp_path))
        corrected = stub._ensure_dif_n_consistent(results)
        stub.ctx.results_object = corrected
        stub._persist_results_object()
        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        block = stored["measurement_results"]["P5_dif"]["X1SESQ5"]
        assert block["n"] == 7694
        assert block["n_recorded_before"] == 7977
        assert block["n_source"] == "dif_analysed_groups_sum"
        assert stored["dif_n_corrections"]
        # The untouched facet keeps its analysed n.
        assert stored["measurement_results"]["P5_dif"]["X1SEX"]["n"] == 18472

    def test_the_orchestrator_seam_is_idempotent(self, tmp_path: Path) -> None:
        results = _recorded_psy_hsls_results()
        (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
        stub = _DifStubOrchestrator(str(tmp_path))
        once = stub._ensure_dif_n_consistent(results)
        before = json.dumps(once, sort_keys=True)
        twice = stub._ensure_dif_n_consistent(once)
        assert json.dumps(twice, sort_keys=True) == before

    def test_the_finalize_seam_corrects_and_rewrites(self, tmp_path: Path) -> None:
        cell = PSY_HSL_R2
        if not (cell / "results.json").is_file():
            pytest.skip("the round-2 recorded cell is not in this checkout")
        shutil_copy = __import__("shutil").copy
        shutil_copy(cell / "results.json", tmp_path / "results.json")
        ctx = SimpleNamespace(results_object=None, data_report=None, errors=[])
        results, _data_report = _load_artifacts(ctx, str(tmp_path))
        block = results["measurement_results"]["P5_dif"]["X1SESQ5"]
        assert block["n"] == 7694
        assert block["n_recorded_before"] == 7977
        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        assert stored["measurement_results"]["P5_dif"]["X1SESQ5"]["n"] == 7694
        assert ctx.errors == []
        # The frozen recorded cell is read-only.
        if (cell / "results.json").is_file():
            frozen = json.loads((cell / "results.json").read_text(encoding="utf-8"))
            assert frozen["measurement_results"]["P5_dif"]["X1SESQ5"]["n"] == 7977