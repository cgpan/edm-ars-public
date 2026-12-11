"""Design conformance reaches VERIFYING (audit issue 3, conformance half).

src/design_conformance.py could tell whether a manuscript's weighted or
clustered claims were supportable, and nothing called it -- a capability that
exists and is never invoked, which is the failure mode this project keeps
finding. The invariant wires it in.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.invariants import CHECKS, RunArtifacts, check_design_conformance

PAPER = "\\documentclass{acmart}\n\\begin{document}\n%s\n\\end{document}\n"


def _run(tmp_path: Path, body: str, dataset: str = "hsls09_public") -> Path:
    (tmp_path / "paper.tex").write_text(PAPER % body, encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps({"dataset": dataset}))
    return tmp_path


class TestFlagged:
    def test_a_weighted_claim_on_hsls_is_supported_after_f22(
        self, tmp_path: Path
    ) -> None:
        """F22 corrected the registry: BRR replicate weights exist in the extract."""
        _run(tmp_path, "We report survey-weighted prevalence estimates.")
        codes = [f.code for f in check_design_conformance(RunArtifacts(str(tmp_path)))]
        assert "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" not in codes

    def test_an_icc_claim_on_reconstructed_clusters_fires(self, tmp_path: Path) -> None:
        _run(tmp_path, "Across 948 school clusters the ICC is 0.03, a negligible ICC.")
        codes = [f.code for f in check_design_conformance(RunArtifacts(str(tmp_path)))]
        assert "DESIGN_ICC_ON_RECONSTRUCTED_CLUSTERS" in codes

    def test_evidence_names_the_dataset(self, tmp_path: Path) -> None:
        _run(tmp_path, "Across 948 school clusters the ICC is 0.03, a negligible ICC.")
        findings = check_design_conformance(RunArtifacts(str(tmp_path)))
        icc_findings = [
            finding
            for finding in findings
            if finding.code == "DESIGN_ICC_ON_RECONSTRUCTED_CLUSTERS"
        ]
        assert icc_findings
        assert icc_findings[0].evidence["dataset"] == "hsls09_public"


class TestSilent:
    def test_an_honest_limitation_is_not_flagged(self, tmp_path: Path) -> None:
        _run(
            tmp_path,
            "Survey weights are not available in this public-use file, so the "
            "estimates are unweighted and not population representative.",
        )
        assert check_design_conformance(RunArtifacts(str(tmp_path))) == []

    def test_the_same_claim_on_els_is_allowed_for_clusters(self, tmp_path: Path) -> None:
        _run(
            tmp_path,
            "Across 752 school clusters the ICC is 0.03, which is negligible.",
            dataset="els_2002",
        )
        codes = [f.code for f in check_design_conformance(RunArtifacts(str(tmp_path)))]
        assert "DESIGN_ICC_ON_RECONSTRUCTED_CLUSTERS" not in codes

    def test_no_paper_is_silent(self, tmp_path: Path) -> None:
        assert check_design_conformance(RunArtifacts(str(tmp_path))) == []


class TestFailsClosed:
    def test_no_dataset_says_it_could_not_check(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text(PAPER % "Text.", encoding="utf-8")
        findings = check_design_conformance(RunArtifacts(str(tmp_path)))
        assert [f.code for f in findings] == ["INV_DESIGN_CHECK_SKIPPED"]

    def test_an_unknown_dataset_says_it_could_not_check(self, tmp_path: Path) -> None:
        _run(tmp_path, "Survey-weighted estimates.", dataset="no_such_dataset")
        findings = check_design_conformance(RunArtifacts(str(tmp_path)))
        assert [f.code for f in findings] == ["INV_DESIGN_CHECK_SKIPPED"]


def test_the_check_is_registered() -> None:
    assert check_design_conformance in CHECKS


def test_the_shipped_registries_declare_a_design() -> None:
    """The check is inert for a dataset that declares nothing."""
    root = Path("data_registry") / "datasets"
    for name in ("hsls09_public", "els_2002"):
        data = yaml.safe_load((root / f"{name}.yaml").read_text(encoding="utf-8"))
        assert "survey_design" in data, name
