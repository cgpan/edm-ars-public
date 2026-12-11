"""§3 methods-quality facts and §4 software versions."""
from __future__ import annotations

import json
from pathlib import Path

from src.methods_quality import assess_run
from src.versions import environment_versions, versions_block


class TestMethodsQuality:
    def test_ordinal_and_dif_are_read_from_results(self, tmp_path: Path) -> None:
        findings = assess_run(
            output_dir=str(tmp_path),
            spec={"task_type": "psychometrics"},
            results={
                "measurement_invariance": {"estimator": "WLSMV", "dif": {"flagged": []}},
                "icc": {"icc": 0.05},
                "cluster_se": True,
            },
            data_report={"survey_design": {"cluster": {"id_variable": "F1SCH_ID"}}},
        )
        by_name = {item["check"]: item for item in findings}
        assert by_name["Likert items analysed as ordinal (WLSMV/ordered)"]["done"]
        assert by_name["DIF matched on the relevant subscale or latent estimate"]["done"]
        assert (tmp_path / "methods_quality.json").exists()

    def test_a_missing_practice_is_a_finding_not_a_crash(self, tmp_path: Path) -> None:
        findings = assess_run(
            output_dir=str(tmp_path),
            spec={"task_type": "psychometrics"},
            results={},
            data_report={},
        )
        assert any(item["done"] is False for item in findings)

    def test_median_split_is_flagged(self, tmp_path: Path) -> None:
        findings = assess_run(
            output_dir=str(tmp_path),
            spec={
                "task_type": "causal_itr",
                "treatment": {"variable": "X", "operationalization": "median_split_binary"},
            },
            results={},
            data_report={},
        )
        by_name = {item["check"]: item for item in findings}
        assert not by_name["Causal exposure not median-split without an estimand reason"]["done"]


class TestVersions:
    def test_versions_come_from_image_pins(self) -> None:
        versions = environment_versions()
        assert versions["python"]
        assert "scikit-learn" in versions["python_packages"]

    def test_the_block_forbids_an_x_version(self) -> None:
        text = versions_block()
        assert "scikit-learn" in text
        assert "never write 1.x" in text
