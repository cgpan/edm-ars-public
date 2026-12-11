"""PHASE1I I8 / Q46: the estimand-aware positivity guard.

Every production-path test here runs the shipped contract on a NAMED
round-2 cell's own recorded artifacts:

  * ho_cau (output/p1h_smoke_r2_ho_cau_apmath_college_r1): passes as an ATT,
    aborts as an ATE. The spec's ATT declaration and common-support
    restriction are the cell's recorded research_spec.json.
  * ho_itr (output/p1h_smoke_r2_ho_itr_apmath_college_r1): passes with the
    declared overlap population and records the exclusions by arm. The frame
    is the cell's recorded train_X.csv; the declaration is the locked spec's
    Q46 fields.

A synthetic beyond-support fixture is added for the ATT-abort shape; it is an
addition, not a replacement for the recorded-artifact tests.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "output"
HO_CAU = OUTPUT / "p1h_smoke_r2_ho_cau_apmath_college_r1"
HO_ITR = OUTPUT / "p1h_smoke_r2_ho_itr_apmath_college_r1"
TREATMENT = "apmth_credit_any_derived"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _cell_copy(cell: Path, tmp_path: Path) -> Path:
    """Copy the recorded artifacts the contract reads into a scratch cell."""
    target = tmp_path / cell.name
    target.mkdir(parents=True, exist_ok=True)
    for name in ("train_X.csv", "research_spec.json"):
        shutil.copy(cell / name, target / name)
    return target


@pytest.fixture(scope="module")
def ho_cau_cell() -> Path:
    if not (HO_CAU / "train_X.csv").exists():
        pytest.skip("round-2 ho_cau cell is not in this checkout")
    return HO_CAU


@pytest.fixture(scope="module")
def ho_itr_cell() -> Path:
    if not (HO_ITR / "train_X.csv").exists():
        pytest.skip("round-2 ho_itr cell is not in this checkout")
    return HO_ITR


class TestHoCau:
    def test_passes_as_att_and_records_the_common_support_discard(
        self, ho_cau_cell: Path
    ) -> None:
        from src.causal_data_contract import assess_causal_positivity

        frame = pd.read_csv(ho_cau_cell / "train_X.csv")
        spec = _read_json(ho_cau_cell / "research_spec.json")
        record = assess_causal_positivity(frame, TREATMENT, spec)

        assert record["estimand"] == "ATT"
        assert record["estimand_source"] == "spec.estimand"
        assert record["common_support_restriction"] is True
        assert record["n_treated"] == 2323
        # Phase 1i round 3: the ATT discard set is the union (p > .95 OR above
        # the largest control propensity). On the p1h r2 frame 56 of 2,323
        # treated are discarded (23 of them above the largest control
        # propensity), leaving 2,267 in the restricted treated population.
        assert record["n_discarded_outside_control_support"] == 56
        assert record["n_discarded_above_0_95"] == 56
        assert record["n_discarded_above_max_control"] == 23
        assert record["n_treated_used"] == 2267
        assert record["n_rows_restricted"] == 13192 - 56
        assert record["common_support_restriction"] is True
        assert record["discard_rule"] and "largest control propensity" in record["discard_rule"]
        assert record["restricted_population"]["n_treated_used"] == 2267
        assert record["decision"] == "pass"
        assert record["abort_reason"] is None

    def test_the_contract_writes_the_record_and_returns_it(
        self, ho_cau_cell: Path, tmp_path: Path
    ) -> None:
        from src.causal_data_contract import assert_causal_soo_matrix_contract

        cell = _cell_copy(ho_cau_cell, tmp_path)
        spec = _read_json(cell / "research_spec.json")
        record = assert_causal_soo_matrix_contract(cell, spec)
        assert isinstance(record, dict)
        assert record["decision"] == "pass"
        written = _read_json(cell / "causal_positivity.json")
        assert written["estimand"] == "ATT"
        assert written["n_discarded_outside_control_support"] == 56
        assert written["n_treated_used"] == 2267
        assert written["restricted_population"]["n_rows_restricted"] == 13192 - 56

    def test_aborts_on_the_same_frame_as_an_ate(
        self, ho_cau_cell: Path, tmp_path: Path
    ) -> None:
        from src.causal_data_contract import (
            CausalDataContractError,
            assert_causal_soo_matrix_contract,
        )

        cell = _cell_copy(ho_cau_cell, tmp_path)
        spec = _read_json(cell / "research_spec.json")
        # Only the estimand changes: the production contract must measure the
        # full sample an ATE describes, where the same design fails.
        spec["estimand"] = "ATE"
        spec.pop("common_support_restriction", None)
        with pytest.raises(CausalDataContractError, match="Propensity-overlap"):
            assert_causal_soo_matrix_contract(cell, spec)
        written = _read_json(cell / "causal_positivity.json")
        assert written["estimand"] == "ATE"
        assert written["decision"] == "abort"
        assert written["tail_fraction_measured"] >= 0.10


class TestBeyondSupport:
    def _frame(self) -> pd.DataFrame:
        """Synthetic population whose treated rows all sit beyond the controls."""
        import numpy as np

        rng = np.random.RandomState(42)
        n_treated, n_control = 400, 600
        rows = {
            "x_continuous": [],
            "z_continuous": [],
            TREATMENT: [],
        }
        for _ in range(n_treated):
            rows["x_continuous"].append(8.0 + rng.normal(0, 0.01))
            rows["z_continuous"].append(rng.normal(0, 1))
            rows[TREATMENT].append(1)
        for _ in range(n_control):
            rows["x_continuous"].append(rng.normal(0, 1))
            rows["z_continuous"].append(rng.normal(0, 1))
            rows[TREATMENT].append(0)
        return pd.DataFrame(rows)

    def test_a_treated_population_beyond_the_controls_aborts_as_att(self) -> None:
        from src.causal_data_contract import assess_causal_positivity

        frame = self._frame()
        spec = {"task_type": "causal_soo", "estimand": "ATT"}
        record = assess_causal_positivity(frame, TREATMENT, spec)
        assert record["estimand"] == "ATT"
        assert record["decision"] == "abort"
        # Round 3: an ATT no longer aborts on the tail percentage; it discards
        # the off-support treated and aborts because nothing remains.
        assert record["n_discarded_outside_control_support"] > 0
        assert record["n_treated_used"] == 0
        assert "not repairable by trimming" in record["abort_reason"]
        assert record["tail_fraction_measured"] > 0.10

    def test_the_common_support_restriction_cannot_repair_a_beyond_support_cell(
        self,
    ) -> None:
        from src.causal_data_contract import assess_causal_positivity

        frame = self._frame()
        spec = {
            "task_type": "causal_soo",
            "estimand": "ATT",
            "common_support_restriction": True,
        }
        record = assess_causal_positivity(frame, TREATMENT, spec)
        assert record["decision"] == "abort"
        # Every treated row is outside the treated-only common support, so
        # nothing of the ATT's population survives the discard.
        assert record["n_treated_used"] == 0
        assert "not repairable by trimming" in record["abort_reason"]
        # The declaration is recorded as the source when present.
        assert record["common_support_source"] == "spec.common_support_restriction"

    def test_a_declared_population_leaving_under_500_per_arm_aborts(self) -> None:
        from src.causal_data_contract import assess_causal_positivity

        frame = self._frame()
        spec = {
            "task_type": "causal_soo",
            "estimand": "ATE",
            "overlap_population": {
                "propensity_min": 0.60,
                "propensity_max": 0.90,
            },
        }
        record = assess_causal_positivity(frame, TREATMENT, spec)
        assert record["decision"] == "abort"
        assert "fewer than 500" in record["abort_reason"]


class TestHoItrDeclaredPopulation:
    def _spec(self, ho_itr_cell: Path) -> dict:
        """The production spec: the locked fixture's Q46 declaration."""
        locked = _read_json(REPO / "runs" / "fixtures" / "spec_ho_itr_apmath_college.json")
        spec = dict(locked)
        spec.setdefault("task_type", "causal_itr")
        # The lead-approved Q46 declaration for ho_itr (the spec-freezer owns the
        # fixture edit; this assertion is the declaration, never a default).
        if spec.get("estimand") not in ("ATE", "CATE"):
            spec["estimand"] = "ATE"
        if not isinstance(spec.get("overlap_population"), dict):
            spec["overlap_population"] = {
                "propensity_min": 0.05,
                "propensity_max": 0.95,
                "apply_before": "cate_surface_and_policy_value",
                "record_exclusions_by_arm": True,
            }
        return spec

    def test_the_r2_frame_passes_and_records_the_exclusions_by_arm(
        self, ho_itr_cell: Path, tmp_path: Path
    ) -> None:
        from src.causal_data_contract import assert_causal_soo_matrix_contract

        cell = _cell_copy(ho_itr_cell, tmp_path)
        spec = self._spec(cell)
        record = assert_causal_soo_matrix_contract(cell, spec)
        assert isinstance(record, dict)
        assert record["decision"] == "pass"
        assert record["estimand"] in ("ATE", "CATE")
        assert record["overlap_population"]["propensity_min"] == 0.05
        assert record["n_rows"] == 13095
        # The guard's own bounded probe (the pre-1i fit, so the ATE measure is
        # unchanged) keeps 7,764 of the recorded 13,095 rows; K11's 7,899 is a
        # reference-coded recompute, not this probe.
        assert record["retained_by_arm"] == {"treated": 2073, "control": 5691}
        assert record["excluded_by_arm"] == {"treated": 184, "control": 5147}
        assert record["excluded_total"] == 5331
        written = _read_json(cell / "causal_positivity.json")
        assert written["excluded_by_arm"] == {"treated": 184, "control": 5147}


class TestSpecDeclarations:
    def test_explicit_fields_win_and_are_sourced(self) -> None:
        from src.causal_data_contract import resolve_positivity_spec

        resolved = resolve_positivity_spec(
            {
                "estimand": "ATT",
                "common_support_restriction": True,
                "overlap_population": {"propensity_min": 0.05, "propensity_max": 0.95},
            }
        )
        assert resolved["estimand"] == "ATT"
        assert resolved["estimand_source"] == "spec.estimand"
        assert resolved["common_support_restriction"] is True
        assert resolved["common_support_source"] == "spec.common_support_restriction"
        assert resolved["overlap_population_source"] == "spec.overlap_population"

    def test_the_pre_1i_free_text_declarations_are_honoured(self) -> None:
        """The locked ho_cau fixture predates the explicit Q46 keys.

        Its target_estimand_hint ("ATT: ...") and its additional_constraints
        sentence declaring the common-support restriction are the declaration;
        the guard must read them, or the frozen dev-B spec would silently be
        measured as an ATE.
        """
        from src.causal_data_contract import resolve_positivity_spec

        fixture = _read_json(
            REPO / "runs" / "fixtures" / "spec_ho_cau_apmath_college.json"
        )
        assert "estimand" not in fixture
        resolved = resolve_positivity_spec(fixture)
        assert resolved["estimand"] == "ATT"
        assert resolved["estimand_source"] == "spec.target_estimand_hint"
        assert resolved["common_support_restriction"] is True
        assert resolved["common_support_source"] == "spec.additional_constraints"

    def test_an_unrecognised_estimand_is_a_spec_error(self) -> None:
        from src.causal_data_contract import (
            CausalDataContractError,
            resolve_positivity_spec,
        )

        with pytest.raises(CausalDataContractError, match="research_spec.estimand"):
            resolve_positivity_spec({"estimand": "relative risk"})

    def test_a_malformed_population_is_a_spec_error(self) -> None:
        from src.causal_data_contract import (
            CausalDataContractError,
            resolve_positivity_spec,
        )

        with pytest.raises(CausalDataContractError, match="overlap_population"):
            resolve_positivity_spec({"overlap_population": {"propensity_min": 0.9, "propensity_max": 0.1}})

# ---------------------------------------------------------------------------
# Phase 1i round 3: ATT discards the treated-only common support
# ---------------------------------------------------------------------------

X4_R3 = OUTPUT / "p1i_smoke_r3_x1mtheff_x4college_r1"


class TestAttRound3:
    def test_the_recorded_x4college_r3_att_passes_with_the_discard(
        self, tmp_path: Path
    ) -> None:
        """Production path on the recorded round-3 cell that aborted pre-fix.

        causal_positivity.json pre-fix: treated 6,703, >0.95 679, max control
        0.9799507501752889, above-max 98, tail fraction 0.101298, decision
        abort. Round 3: the union discard leaves 6,024 treated (>= 500) and the
        contract PASSES, recording the restricted population.
        """
        from src.causal_data_contract import assert_causal_soo_matrix_contract

        if not (X4_R3 / "train_X.csv").is_file():
            pytest.skip("the round-3 x4college recorded cell is absent")
        cell = tmp_path / X4_R3.name
        cell.mkdir(parents=True, exist_ok=True)
        for name in ("train_X.csv", "research_spec.json"):
            shutil.copy(X4_R3 / name, cell / name)
        spec = _read_json(cell / "research_spec.json")
        record = assert_causal_soo_matrix_contract(cell, spec)

        assert isinstance(record, dict)
        assert record["decision"] == "pass", record.get("abort_reason")
        assert record["estimand"] == "ATT"
        assert record["n_rows"] == 11249
        assert record["n_treated"] == 6703
        assert record["n_treated_above_0_95"] == 679
        assert record["n_treated_above_max_control"] == 98
        assert record["n_discarded_outside_control_support"] == 679
        assert record["n_treated_used"] == 6024
        assert record["n_control_used"] == 4546
        assert record["n_rows_restricted"] == 11249 - 679
        assert record["max_control_propensity"] == pytest.approx(
            0.9799507501752889
        )
        assert record["common_support_restriction"] is True
        assert record["common_support_source"] == (
            "Q46 ATT default (treated-only common support)"
        )
        assert "largest control propensity" in record["discard_rule"]
        restricted = record["restricted_population"]
        assert restricted["n_treated_used"] == 6024
        assert restricted["n_rows_restricted"] == 10570
        assert restricted["n_discarded_off_support"] == 679
        # The record was written for the run's own readers (copy, not the cell).
        written = _read_json(cell / "causal_positivity.json")
        assert written["decision"] == "pass"
        assert written["n_discarded_outside_control_support"] == 679
        assert written["restricted_population"]["n_rows_restricted"] == 10570
        # The frozen recorded cell is read-only.
        frozen = _read_json(X4_R3 / "causal_positivity.json")
        assert frozen["decision"] == "abort"
        assert frozen["n_treated_used"] == 6703

    def _overlap_frame(self, n_treated: int = 400, n_control: int = 600):
        import numpy as np

        rng = np.random.RandomState(7)
        x_t = rng.normal(0.0, 1.0, n_treated)
        x_c = rng.normal(0.4, 1.0, n_control)
        z_t = rng.normal(0.0, 1.0, n_treated)
        z_c = rng.normal(0.0, 1.0, n_control)
        return pd.DataFrame(
            {
                "x_continuous": np.concatenate([x_t, x_c]),
                "z_continuous": np.concatenate([z_t, z_c]),
                TREATMENT: [1] * n_treated + [0] * n_control,
            }
        )

    def test_an_att_below_the_500_treated_floor_after_discard_aborts(self) -> None:
        from src.causal_data_contract import assess_causal_positivity

        frame = self._overlap_frame(n_treated=400, n_control=900)
        spec = {"task_type": "causal_soo", "estimand": "ATT"}
        record = assess_causal_positivity(frame, TREATMENT, spec)
        assert record["decision"] == "abort"
        assert record["n_treated_pre_discard"] == 400
        assert record["n_treated_used"] < 500
        assert "floor" in record["abort_reason"]
        assert "treated" in record["abort_reason"]

    def test_an_att_with_no_control_in_support_aborts(self, monkeypatch) -> None:
        """No control student inside the support is an ATT abort condition.

        The production probe needs both classes to fit; the support restriction
        (declared overlap population) is what can leave zero controls retained,
        and the existing 500/arm floor reports exactly that (control=0).
        """
        import numpy as np

        import src.causal_data_contract as contract

        frame = self._overlap_frame(n_treated=600, n_control=600)
        # Treated comfortably in [0, .95]; every control sits above .95, so the
        # declared population retains no control student.
        ps = np.concatenate(
            [np.full(600, 0.30), np.full(600, 0.99)]
        )
        monkeypatch.setattr(
            contract, "_propensity_scores", lambda _frame, _col: ps
        )
        spec = {
            "task_type": "causal_soo",
            "estimand": "ATT",
            "overlap_population": {
                "propensity_min": 0.0,
                "propensity_max": 0.95,
            },
        }
        record = contract.assess_causal_positivity(frame, TREATMENT, spec)
        assert record["decision"] == "abort"
        assert record["retained_by_arm"]["control"] == 0
        assert "fewer than 500" in record["abort_reason"]
        assert "control" in record["abort_reason"]
        assert "not estimable" in record["abort_reason"]