"""Phase 1i round-1 fix: the ITR record contract (M6 primary keys, M7 parity).

Round-1 ho_itr blocked with primary_analysis_failed: the generated ITR code
recorded estimates.M6 with status="failed" (degenerate treat-all rule) and
omitted the three keys the spec declares as the primary analysis
(policy_value, value_gain_treat_all, value_gain_treat_none). x1mtheff_itr
blocked with required_display_missing because
results.estimates.M7.subgroup_value_parity was recorded as an EMPTY mapping,
which cannot build itr_tab3_subgroups.

The producer contract is src.itr_contract: it fills the declared M6 keys from
the recorded M7 policy evaluation (arithmetic only), records the provenance,
and names the subgroup parity structure problem instead of treating an empty
mapping as present. These tests run it on the round-1 recorded cells.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.finalize import _collect_primary_analysis, _load_artifacts
from src.itr_contract import (
    ensure_itr_contract,
    ensure_primary_analysis_keys,
    subgroup_value_parity_problems,
    subgroup_value_parity_usable,
)
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]
HO_ITR = ROOT / "output" / "p1i_smoke_r1_ho_itr_apmath_college_r1"
X1_ITR = ROOT / "output" / "p1i_smoke_r1_x1mtheff_itr_r1"

PARITY_OK = {
    "X1SEX": {
        "Female": {
            "policy_value": 0.62,
            "n": 120,
            "n_positive": 74,
            "ci_lower": 0.55,
            "ci_upper": 0.69,
        }
    }
}


class _StubOrchestrator(Orchestrator):
    def __init__(self, output_dir: str) -> None:  # noqa: D107 - test stub
        self.ctx = SimpleNamespace(output_dir=output_dir, results_object={})
        self.log_lines: list[str] = []

    def _log(self, *args, **kwargs) -> None:  # noqa: D102 - test stub
        self.log_lines.append(" ".join(str(arg) for arg in args))


def _recorded(path: Path) -> dict:
    if not (path / "results.json").is_file():
        pytest.skip("the round-1 recorded cells are not in this checkout")
    return json.loads((path / "results.json").read_text(encoding="utf-8"))


class TestM6PrimaryKeys:
    def test_the_recorded_cell_gains_the_declared_keys_honestly(self) -> None:
        results = _recorded(HO_ITR)
        estimates = results["estimates"]
        m6, m7 = estimates["M6"], estimates["M7"]
        assert not all(
            key in m6
            for key in ("policy_value", "value_gain_treat_all", "value_gain_treat_none")
        )
        ensure_primary_analysis_keys(results)
        assert m6["policy_value"] == pytest.approx(m7["policy_value"])
        assert m6["value_gain_treat_all"] == pytest.approx(
            m7["policy_value"] - m7["value_treat_all"]
        )
        assert m6["value_gain_treat_none"] == pytest.approx(
            m7["policy_value"] - m7["value_treat_none"]
        )
        assert m6["primary_analysis_keys_derived"] == {
            "policy_value": "estimates.M7.policy_value",
            "value_gain_treat_all": "estimates.M7.policy_value - estimates.M7.value_treat_all",
            "value_gain_treat_none": "estimates.M7.policy_value - estimates.M7.value_treat_none",
        }
        assert "no fabrication" in m6["primary_analysis_keys_source"]

    def test_the_fill_is_idempotent(self) -> None:
        results = _recorded(HO_ITR)
        ensure_primary_analysis_keys(results)
        before = json.dumps(results["estimates"]["M6"], sort_keys=True)
        ensure_primary_analysis_keys(results)
        assert json.dumps(results["estimates"]["M6"], sort_keys=True) == before

    def test_it_does_not_overwrite_a_recorded_value(self) -> None:
        results = _recorded(HO_ITR)
        m6 = results["estimates"]["M6"]
        m6["policy_value"] = 0.123
        ensure_primary_analysis_keys(results)
        assert m6["policy_value"] == pytest.approx(0.123)

    def test_the_primary_analysis_check_passes_on_the_contracted_results(
        self, tmp_path: Path
    ) -> None:
        cell = HO_ITR
        if not (cell / "results.json").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        for name in ("results.json", "research_spec.json"):
            shutil.copy(cell / name, tmp_path / name)
        results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        record = _collect_primary_analysis(str(tmp_path), results)
        assert record["declared"] is True
        assert record["method"] == "M6"
        assert record["missing_keys"] == []
        assert record["failed"] is False


class TestM7SubgroupParity:
    def test_the_recorded_empty_mapping_is_named(self) -> None:
        results = _recorded(X1_ITR)
        parity = results["estimates"]["M7"]["subgroup_value_parity"]
        assert parity == {}
        problems = subgroup_value_parity_problems(parity)
        assert problems
        assert "empty mapping" in problems[0]
        assert subgroup_value_parity_usable(parity) is False

    def test_a_populated_mapping_is_usable(self) -> None:
        assert subgroup_value_parity_usable(PARITY_OK) is True
        problems = subgroup_value_parity_problems(
            {"X1SEX": {"Female": {"n": 10}}}
        )
        assert problems and "no numeric policy_value" in problems[0]

    def test_the_contract_records_the_structure_verdict_without_inventing_rows(
        self,
    ) -> None:
        results = _recorded(X1_ITR)
        ensure_itr_contract(results)
        m7 = results["estimates"]["M7"]
        assert m7["subgroup_value_parity"] == {}
        assert m7["subgroup_value_parity_problems"]
        assert "empty mapping" in m7["subgroup_value_parity_problems"][0]


class TestProductionSeams:
    def test_the_orchestrator_seam_contracts_and_persists(
        self, tmp_path: Path
    ) -> None:
        results = _recorded(HO_ITR)
        (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
        stub = _StubOrchestrator(str(tmp_path))
        contracted = stub._ensure_itr_contract(results)
        stub.ctx.results_object = contracted
        stub._persist_results_object()
        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        m6 = stored["estimates"]["M6"]
        assert m6["policy_value"] is not None
        assert "policy_value" in m6.get("primary_analysis_keys_derived", {})

    def test_the_finalize_seam_contracts_and_rewrites(self, tmp_path: Path) -> None:
        cell = HO_ITR
        if not (cell / "results.json").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        shutil.copy(cell / "results.json", tmp_path / "results.json")
        ctx = SimpleNamespace(results_object=None, data_report=None, errors=[])
        results, _data_report = _load_artifacts(ctx, str(tmp_path))
        m6 = results["estimates"]["M6"]
        assert m6["policy_value"] is not None
        stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        assert stored["estimates"]["M6"]["policy_value"] == pytest.approx(
            m6["policy_value"]
        )
        assert ctx.errors == []
