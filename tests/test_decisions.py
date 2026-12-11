"""Decision fields are computed, not written (Phase 1b §2.5).

Phase 1 shipped a paper whose LLM headline said scalar invariance failed while
the computed invariance block said it held. These tests pin the recomputation
and the overwrite record.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.decisions import (
    apply_decisions,
    best_model,
    compute_decisions,
    dif_flagged_items,
    highest_invariance_level,
    primary_estimate_present,
)


def _invariance(level: str, dcfi: float = -0.004, drmsea: float = -0.009) -> dict:
    """A coherent invariance block: the steps agree with the level."""
    fail = {"delta_cfi": -0.05, "delta_rmsea": 0.03, "converged": True}
    hold = {"delta_cfi": dcfi, "delta_rmsea": drmsea, "converged": True}
    metric = hold if level in ("metric", "scalar", "strict") else fail
    scalar = hold if level in ("scalar", "strict") else fail
    return {
        "measurement_results": {
            "P6_invariance": {
                "BYSEX": {
                    "highest_level_held": level,
                    "steps": {
                        "configural": {"fit": {"cfi": 0.96}, "converged": True},
                        "metric": metric,
                        "scalar": scalar,
                    },
                }
            }
        }
    }


class TestInvariance:
    def test_scalar_licenses_mean_comparison(self) -> None:
        d = compute_decisions(_invariance("scalar"))
        assert d["invariance_highest_level"] == "scalar"
        assert d["group_mean_comparison_permitted"] is True

    def test_metric_does_not(self) -> None:
        d = compute_decisions(_invariance("metric"))
        assert d["group_mean_comparison_permitted"] is False

    def test_a_failing_delta_is_not_overridden_by_the_wrapper_label(self) -> None:
        """The number wins: a block that says 'scalar' with a failing delta-CFI
        is recomputed from the steps, not trusted."""
        payload = _invariance("scalar", dcfi=-0.05)
        assert highest_invariance_level(payload) == "configural"

    def test_two_groups_take_the_lower_level(self) -> None:
        payload = _invariance("scalar")
        payload["measurement_results"]["P6_invariance"]["BYRACE"] = {
            "highest_level_held": "metric"
        }
        assert highest_invariance_level(payload) == "metric"

    def test_no_invariance_block_is_none(self) -> None:
        assert highest_invariance_level({}) is None


class TestDif:
    def test_flagged_items_are_collected(self) -> None:
        results = {
            "measurement_results": {
                "P5_dif": {
                    "BYSEX": {
                        "items": [
                            {"item": "A", "flagged": True},
                            {"item": "B", "flagged": False},
                            {"item": "C", "flagged": True},
                        ]
                    }
                }
            }
        }
        assert dif_flagged_items(results) == ["A", "C"]


class TestBestModel:
    def test_argmax_of_the_primary_metric(self) -> None:
        results = {
            "primary_metric": "auc",
            "all_models": {
                "logit": {"metrics": {"auc": 0.71}},
                "rf": {"metrics": {"auc": 0.78}},
            },
        }
        assert best_model(results) == "rf"

    def test_lower_is_better_for_rmse(self) -> None:
        results = {
            "primary_metric": "rmse",
            "all_models": {
                "logit": {"metrics": {"rmse": 0.61}},
                "rf": {"metrics": {"rmse": 0.58}},
            },
        }
        assert best_model(results) == "rf"


class TestPrimaryEstimate:
    def test_an_empty_run_has_none(self) -> None:
        assert primary_estimate_present({"errors": ["crashed"]}) is False

    def test_a_measurement_run_has_one(self) -> None:
        assert primary_estimate_present(_invariance("scalar")) is True


class TestOverwrite:
    def test_the_headline_is_rewritten_and_recorded(self, tmp_path: Path) -> None:
        results = _invariance("scalar")
        results["headline"] = "Scalar invariance does not hold; do not compare means."
        before = results["headline"]
        updated, overwritten = apply_decisions(results, str(tmp_path))
        assert "scalar" in updated["headline"]
        assert updated["headline"] != before
        assert overwritten["headline"]["before"].startswith("Scalar invariance does not")
        assert (tmp_path / "decision_overwrites.json").exists()

    def test_a_field_the_model_got_right_is_not_flagged(self, tmp_path: Path) -> None:
        results = _invariance("scalar")
        results["group_mean_comparison_permitted"] = True
        _updated, overwritten = apply_decisions(results, str(tmp_path))
        assert "group_mean_comparison_permitted" not in overwritten


# ---------------------------------------------------------------------------
# Phase 1j WP4: list-shaped ladders and ladders that established nothing
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def _as_list_shape(payload: dict) -> dict:
    """The same ladder as analysis_helpers.psy_invariance returns it since 1i."""
    for block in payload["measurement_results"]["P6_invariance"].values():
        block["steps"] = [dict(info, step=name) for name, info in block["steps"].items()]
    return payload


class TestLadderShapes:
    def test_a_list_shaped_ladder_is_read_like_the_dict_shaped_one(self) -> None:
        for level in ("metric", "scalar"):
            assert highest_invariance_level(_as_list_shape(_invariance(level))) == level
        d = compute_decisions(_as_list_shape(_invariance("scalar")))
        assert d["group_mean_comparison_permitted"] is True
        assert highest_invariance_level(_as_list_shape(_invariance("scalar", dcfi=-0.05))) == "configural"

    def test_an_errored_ladder_establishes_no_level(self, tmp_path: Path) -> None:
        """hsls r1/r2 in the 1i batch: psy_invariance raised and the block holds
        only the error. The old recompute scored it 'configural held'."""
        results = {"measurement_results": {"P6_invariance": {
            "X1SEX": {"error": "psy_invariance() got an unexpected keyword argument 'levels'"},
        }}}
        d = compute_decisions(results)
        assert d["invariance_highest_level"] is None
        assert d["group_mean_comparison_permitted"] is False
        updated, _overwritten = apply_decisions(results, str(tmp_path))
        assert "configural" not in str(updated.get("headline"))

    def test_one_errored_group_leaves_the_scale_without_a_level(self) -> None:
        payload = _invariance("scalar")
        payload["measurement_results"]["P6_invariance"]["X1SESQ5"] = {"error": "ladder failed"}
        assert highest_invariance_level(payload) is None

    def test_a_poor_configural_fit_is_the_none_result(self) -> None:
        payload = _invariance("scalar")
        payload["measurement_results"]["P6_invariance"]["BYSEX"]["steps"]["configural"]["fit"]["cfi"] = 0.85
        d = compute_decisions(payload)
        assert d["invariance_highest_level"] == "none"
        assert d["group_mean_comparison_permitted"] is False
        updated, _overwritten = apply_decisions(payload)
        assert "no level of measurement invariance was established" in updated["headline"]

    def test_an_unconverged_configural_model_establishes_no_level(self) -> None:
        payload = _invariance("scalar")
        payload["measurement_results"]["P6_invariance"]["BYSEX"]["steps"]["configural"]["converged"] = False
        assert highest_invariance_level(payload) is None


def test_the_recorded_1i_ladders_are_recomputed_to_their_wrapper_labels() -> None:
    """Every recorded 1i P6 block (batch and smoke rounds, both step shapes):
    an evaluated ladder recomputes to the wrapper's own label, an errored one
    to no level. Before this fix every list-shaped block raised."""
    import pytest

    blocks = []
    for path in sorted((ROOT / "output").glob("p1i*psy*/results.json")):
        results = json.loads(path.read_text(encoding="utf-8"))
        for group, block in ((results.get("measurement_results") or {}).get("P6_invariance") or {}).items():
            if isinstance(block, dict):
                blocks.append((path.parent.name, group, block))
    if not blocks:
        pytest.skip("1i psychometric records not present")
    shapes = set()
    for cell, group, block in blocks:
        single = {"measurement_results": {"P6_invariance": {group: block}}}
        level = highest_invariance_level(single)
        if block.get("error"):
            assert level is None, (cell, group)
        else:
            shapes.add(type(block.get("steps")).__name__)
            assert level == block.get("highest_level_held"), (cell, group, level)
    assert shapes == {"dict", "list"}


class TestComparisonLicence:
    def test_a_battery_without_p6_rules_the_comparison_out(self, tmp_path: Path) -> None:
        """1i els r3: battery P1-P5, a ladder run anyway, comparison recorded as permitted."""
        results = _as_list_shape(_invariance("scalar"))
        results["group_mean_comparison_permitted"] = True
        spec = {"method_battery": ["P1", "P2", "P3", "P4", "P5"]}
        updated, overwritten = apply_decisions(results, str(tmp_path), spec=spec)
        assert updated["group_mean_comparison_permitted"] is False
        assert overwritten["group_mean_comparison_permitted"] == {"before": True, "after": False}
        assert "no P6" in updated["group_mean_comparison_not_licensed"]

    def test_the_licence_rules_the_comparison_out(self) -> None:
        spec = {"method_battery": ["P1", "P2", "P3", "P5", "P6"],
                "invariance_and_comparison_license": {"group_mean_comparison_permitted": False}}
        d = compute_decisions(_invariance("scalar"), spec)
        assert d["group_mean_comparison_permitted"] is False
        assert d["invariance_highest_level"] == "scalar"  # the evidence is still reported

    def test_a_p6_battery_without_a_licence_keeps_the_evidence_decision(self) -> None:
        d = compute_decisions(_invariance("scalar"), {"method_battery": ["P1", "P2", "P3", "P5", "P6"]})
        assert d["group_mean_comparison_permitted"] is True
        assert "group_mean_comparison_not_licensed" not in d


class TestEveryAdoptionRecomputesTheDecisions:
    def _orchestrator(self, tmp_path: Path, battery: list) -> object:
        from types import SimpleNamespace

        from src.orchestrator import Orchestrator

        orch = object.__new__(Orchestrator)
        orch.ctx = SimpleNamespace(
            output_dir=str(tmp_path), log=[], errors=[], data_report={},
            research_spec={"task_type": "psychometrics"},
            locked_research_spec={"method_battery": battery},
        )
        return orch

    def test_a_revision_cycle_result_gets_code_decisions(self, tmp_path: Path) -> None:
        """1i smoke r3 hsls: the cycle-2 result kept 'configural / not licensed'
        beside its own scalar ladder, because only ANALYZING applied decisions."""
        orch = self._orchestrator(tmp_path, ["P1", "P2", "P3", "P5", "P6"])
        revised = _invariance("scalar")
        revised.update(invariance_highest_level="configural", group_mean_comparison_permitted=False,
                       headline="Invariance held at the configural level only.")
        out = orch._canonicalise_analysis_result(revised)
        assert out["invariance_highest_level"] == "scalar"
        assert out["group_mean_comparison_permitted"] is True
        assert "scalar" in out["headline"]
        resumed = orch._canonicalise_analysis_result(
            dict(_invariance("scalar"), invariance_highest_level="configural"), resumed=True
        )
        assert resumed["invariance_highest_level"] == "configural"  # recorded decisions kept on resume

    def test_the_overwrite_record_is_append_only(self, tmp_path: Path) -> None:
        legacy = {"best_model": {"before": "x", "after": "y"}}
        (tmp_path / "decision_overwrites.json").write_text(json.dumps(legacy), encoding="utf-8")
        first = _invariance("scalar")
        first["group_mean_comparison_permitted"] = False
        apply_decisions(first, str(tmp_path))
        apply_decisions(first, str(tmp_path))  # nothing left to overwrite: no new record
        second = _invariance("metric")
        second["group_mean_comparison_permitted"] = True
        apply_decisions(second, str(tmp_path))
        history = json.loads((tmp_path / "decision_overwrites.json").read_text(encoding="utf-8"))
        assert [entry["overwritten"].get("group_mean_comparison_permitted") for entry in history[1:]] == [
            {"before": False, "after": True}, {"before": True, "after": False},
        ]
        assert history[0] == {"overwritten": legacy}
