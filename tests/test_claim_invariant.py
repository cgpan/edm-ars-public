"""The comparative-claim invariant (audit section 7, claims ledger).

"The model outperformed the baseline" carries no numeral, so nothing checked
it -- while every number in the paper could be correct.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.invariants import CHECKS, RunArtifacts, check_comparative_claims_contradicted

PAPER = (
    "\\documentclass{acmart}\n\\begin{document}\n"
    "\\section{Results}\n%s\n\\end{document}\n"
)
RESULTS = {
    "best_model": "XGBoost",
    "primary_metric": "AUC",
    "all_models": {
        "XGBoost": {"auc": 0.812},
        "RandomForest": {"auc": 0.790},
    },
}


def _run(tmp_path: Path, sentence: str, results: dict | None = RESULTS) -> Path:
    (tmp_path / "paper.tex").write_text(PAPER % sentence, encoding="utf-8")
    if results is not None:
        (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return tmp_path


class TestContradicted:
    def test_a_false_ordering_fires(self, tmp_path: Path) -> None:
        _run(tmp_path, "Random Forest outperformed XGBoost on the test set.")
        findings = check_comparative_claims_contradicted(RunArtifacts(str(tmp_path)))
        assert [f.code for f in findings] == ["INV_COMPARATIVE_CLAIM_CONTRADICTED"]
        assert findings[0].severity == "critical"

    def test_the_evidence_names_both_models(self, tmp_path: Path) -> None:
        _run(tmp_path, "Random Forest outperformed XGBoost.")
        (finding,) = check_comparative_claims_contradicted(RunArtifacts(str(tmp_path)))
        assert finding.evidence["subject"] == "Random Forest"
        assert finding.evidence["object"] == "XGBoost"
        assert finding.evidence["metric"] == "auc"


class TestSilent:
    def test_a_true_ordering_is_not_a_finding(self, tmp_path: Path) -> None:
        _run(tmp_path, "XGBoost outperformed Random Forest.")
        assert check_comparative_claims_contradicted(RunArtifacts(str(tmp_path))) == []

    def test_an_unknown_model_is_not_evidence_of_a_defect(self, tmp_path: Path) -> None:
        _run(tmp_path, "XGBoost outperformed MagicNet.")
        assert check_comparative_claims_contradicted(RunArtifacts(str(tmp_path))) == []

    def test_no_results_is_not_a_finding(self, tmp_path: Path) -> None:
        _run(tmp_path, "Random Forest outperformed XGBoost.", results=None)
        assert check_comparative_claims_contradicted(RunArtifacts(str(tmp_path))) == []

    def test_no_paper_is_not_a_finding(self, tmp_path: Path) -> None:
        assert check_comparative_claims_contradicted(RunArtifacts(str(tmp_path))) == []

    def test_prose_without_comparisons_is_not_a_finding(self, tmp_path: Path) -> None:
        _run(tmp_path, "The analysis used a held-out test set.")
        assert check_comparative_claims_contradicted(RunArtifacts(str(tmp_path))) == []


def test_the_check_is_registered() -> None:
    assert check_comparative_claims_contradicted in CHECKS
