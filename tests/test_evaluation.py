"""The paired evaluation harness, tested offline.

Nothing here runs the pipeline. These tests build synthetic run directories and
check that the five deterministic metrics are read from artifacts, that
unmeasured values stay unmeasured, and that a held-out spec cannot appear in a
tuning arm.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation import (
    METRICS,
    EvaluationError,
    ResearchSpec,
    check_arm,
    compare_arms,
    compute_run_metrics,
    load_specs,
    paired_difference,
    summarise_arm,
)


def _run(
    root: Path,
    findings: list[dict] | None = None,
    refs: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if findings is not None:
        (root / "invariants.json").write_text(json.dumps({"findings": findings}))
    if refs is not None:
        (root / "references_verification.json").write_text(json.dumps(refs))
    return root


class TestRunMetrics:
    def test_a_critical_finding_counts_as_blocking(self, tmp_path: Path) -> None:
        _run(tmp_path, [{"code": "INV_X", "severity": "critical"}])
        metrics = compute_run_metrics(tmp_path)
        assert metrics.values["blocking_findings"] == 1.0

    def test_major_findings_do_not_count_as_blocking(self, tmp_path: Path) -> None:
        _run(tmp_path, [{"code": "INV_X", "severity": "major"}])
        assert compute_run_metrics(tmp_path).values["blocking_findings"] == 0.0

    def test_numeric_mismatches_have_their_own_count(self, tmp_path: Path) -> None:
        _run(
            tmp_path,
            [
                {"code": "INV_TABLE_NUMERALS_UNRECONCILED", "severity": "critical"},
                {"code": "INV_PROSE_NUMERAL_UNBOUND", "severity": "major"},
                {"code": "INV_SHAP_RANK_DISAGREEMENT", "severity": "minor"},
            ],
        )
        values = compute_run_metrics(tmp_path).values
        assert values["numeric_mismatches"] == 2.0
        assert values["blocking_findings"] == 1.0

    def test_a_compile_failure_is_a_flag(self, tmp_path: Path) -> None:
        _run(tmp_path, [{"code": "INV_LATEX_NO_PDF", "severity": "critical"}])
        assert compute_run_metrics(tmp_path).values["compile_failed"] == 1.0

    def test_design_conformance_failures_are_counted(self, tmp_path: Path) -> None:
        _run(
            tmp_path,
            [{"code": "DESIGN_WEIGHT_CLAIM_UNSUPPORTED", "severity": "critical"}],
        )
        assert compute_run_metrics(tmp_path).values["design_conformance_failures"] == 1.0

    def test_unverifiable_citations_come_from_the_resolver_report(
        self, tmp_path: Path
    ) -> None:
        _run(tmp_path, [], {"counts": {"resolved": 9, "not_found": 3, "unresolved": 1}})
        assert compute_run_metrics(tmp_path).values["unverifiable_citations"] == 3.0

    def test_a_missing_invariant_file_leaves_the_metrics_unmeasured(
        self, tmp_path: Path
    ) -> None:
        metrics = compute_run_metrics(tmp_path)
        assert metrics.values["blocking_findings"] is None
        assert "blocking_findings" in metrics.missing
        assert "unverifiable_citations" in metrics.missing

    def test_a_missing_resolver_report_is_not_zero(self, tmp_path: Path) -> None:
        _run(tmp_path, [])
        metrics = compute_run_metrics(tmp_path)
        assert metrics.values["unverifiable_citations"] is None

    def test_corrupt_json_is_unmeasured_not_a_crash(self, tmp_path: Path) -> None:
        (tmp_path / "invariants.json").write_text("{not json")
        assert compute_run_metrics(tmp_path).values["blocking_findings"] is None


class TestSpecs:
    def test_a_list_file(self, tmp_path: Path) -> None:
        path = tmp_path / "specs.json"
        path.write_text(json.dumps([
            {"spec_id": "s1", "path": "s1.json", "held_out": True},
            {"spec_id": "s2"},
        ]))
        specs = load_specs(path)
        assert [s.spec_id for s in specs] == ["s1", "s2"]
        assert specs[0].held_out is True

    def test_a_directory_of_specs(self, tmp_path: Path) -> None:
        (tmp_path / "a.json").write_text("{}")
        (tmp_path / "b.json").write_text("{}")
        assert [s.spec_id for s in load_specs(tmp_path)] == ["a", "b"]

    def test_an_empty_directory_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(EvaluationError):
            load_specs(tmp_path)

    def test_a_spec_without_an_id_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "specs.json"
        path.write_text(json.dumps([{"path": "x"}]))
        with pytest.raises(EvaluationError):
            load_specs(path)


class TestHeldOutEnforcement:
    def test_a_tuning_arm_may_not_contain_a_held_out_spec(self) -> None:
        specs = [ResearchSpec("s1", "p", held_out=True), ResearchSpec("s2", "p")]
        with pytest.raises(EvaluationError, match="s1"):
            check_arm(specs, "tune")

    def test_a_reporting_arm_may(self) -> None:
        check_arm([ResearchSpec("s1", "p", held_out=True)], "report")

    def test_a_tuning_arm_without_held_out_specs_is_fine(self) -> None:
        check_arm([ResearchSpec("s1", "p")], "tune")


class TestPairedDifference:
    def test_a_known_difference(self) -> None:
        result = paired_difference(
            {"s1": [2.0], "s2": [4.0]}, {"s1": [1.0], "s2": [1.0]}
        )
        assert result["n_pairs"] == 2
        assert result["mean_difference"] == pytest.approx(-2.0)

    def test_regenerations_average_within_a_spec(self) -> None:
        result = paired_difference({"s1": [1.0, 3.0]}, {"s1": [2.0, 4.0]})
        assert result["per_spec"]["s1"]["before"] == pytest.approx(2.0)
        assert result["mean_difference"] == pytest.approx(1.0)

    def test_the_interval_brackets_the_point(self) -> None:
        before = {f"s{i}": [float(i)] for i in range(10)}
        after = {f"s{i}": [float(i) - 0.5] for i in range(10)}
        result = paired_difference(before, after)
        assert result["ci_lower"] <= result["mean_difference"] <= result["ci_upper"]

    def test_no_shared_specs_is_reported(self) -> None:
        result = paired_difference({"a": [1.0]}, {"b": [1.0]})
        assert result["n_pairs"] == 0

    def test_the_bootstrap_is_deterministic(self) -> None:
        before = {f"s{i}": [float(i % 3)] for i in range(20)}
        after = {f"s{i}": [float(i % 2)] for i in range(20)}
        a = paired_difference(before, after, seed=7)
        b = paired_difference(before, after, seed=7)
        assert (a["ci_lower"], a["ci_upper"]) == (b["ci_lower"], b["ci_upper"])


class TestCompareArms:
    def _metrics(self, tmp_path: Path, name: str, findings: list[dict]) -> object:
        return compute_run_metrics(_run(tmp_path / name, findings))

    def test_a_real_improvement_is_detected(self, tmp_path: Path) -> None:
        before = {
            "s1": self._metrics(tmp_path, "b1", [{"code": "INV_X", "severity": "critical"}])
        }
        after = {"s1": self._metrics(tmp_path, "a1", [])}
        report = compare_arms(before, after)  # type: ignore[arg-type]
        assert report["metrics"]["blocking_findings"]["mean_difference"] == -1.0

    def test_unmeasured_values_are_dropped_and_counted(self, tmp_path: Path) -> None:
        before = {"s1": self._metrics(tmp_path, "b1", [])}
        after = {"s1": self._metrics(tmp_path, "a1", [])}
        report = compare_arms(before, after)  # type: ignore[arg-type]
        # references_verification.json was never written in either arm
        assert report["dropped"]["unverifiable_citations"] == 2
        assert report["metrics"]["unverifiable_citations"]["n_pairs"] == 0

    def test_every_metric_appears_in_the_report(self, tmp_path: Path) -> None:
        before = {"s1": self._metrics(tmp_path, "b1", [])}
        report = compare_arms(before, {"s1": self._metrics(tmp_path, "a1", [])})  # type: ignore[arg-type]
        assert set(report["metrics"]) == set(METRICS)


class TestSummarise:
    def test_mean_and_sd(self, tmp_path: Path) -> None:
        runs = {
            "s1": compute_run_metrics(_run(tmp_path / "a", [{"code": "X", "severity": "critical"}])),
            "s2": compute_run_metrics(_run(tmp_path / "b", [])),
        }
        summary = summarise_arm(runs)
        assert summary["blocking_findings"]["n"] == 2
        assert summary["blocking_findings"]["mean"] == pytest.approx(0.5)
        assert summary["blocking_findings"]["sd"] == pytest.approx(0.7071, abs=1e-3)

    def test_one_run_has_no_sd(self, tmp_path: Path) -> None:
        summary = summarise_arm({"s1": compute_run_metrics(_run(tmp_path, []))})
        assert summary["blocking_findings"]["sd"] is None
