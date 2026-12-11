"""Metric attribution (audit section 7: claims tied to artifacts).

INV_PROSE_NUMERAL_UNBOUND checks that a value exists somewhere. A sentence
attributes it to a MODEL, and that is a stronger claim. "Random Forest achieved
an AUC of 0.812" passes the existence check whenever 0.812 is XGBoost's -- a
misattribution no reader can catch.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.claims import (
    CONTRADICTED,
    SUPPORTED,
    UNVERIFIABLE,
    extract_metric_claims,
    verify_metric_claims,
)
from src.invariants import CHECKS, RunArtifacts, check_metric_attribution

RESULTS = {
    "primary_metric": "AUC",
    "all_models": {
        "XGBoost": {"auc": 0.8123},
        "RandomForest": {"auc": 0.7902},
        "LogisticRegression": {"auc": 0.7604},
    },
}
PAPER = "\\documentclass{acmart}\n\\begin{document}\n%s\n\\end{document}\n"


class TestExtraction:
    def test_a_metric_sentence(self) -> None:
        (claim,) = extract_metric_claims("XGBoost achieved an AUC of 0.812.")
        assert claim.model == "XGBoost"
        assert claim.metric == "auc"
        assert claim.value == 0.812

    def test_metric_names_are_case_insensitive(self) -> None:
        # The first version compiled the metric class case-sensitively and
        # extracted nothing from real manuscripts, which write AUC.
        assert extract_metric_claims("XGBoost reached an AUC of 0.812.")
        assert extract_metric_claims("XGBoost reached an rmse of 0.612.")

    def test_the_article_and_the_word_model_are_stripped(self) -> None:
        (claim,) = extract_metric_claims(
            "The Random Forest model reported RMSE = 0.651."
        )
        assert claim.model == "Random Forest"
        assert claim.metric == "rmse"
        assert claim.value == 0.651

    def test_a_second_metric_in_one_sentence_is_NOT_attributed(self) -> None:
        """Known limitation, pinned rather than hidden.

        "reported RMSE = 0.651 and F1 of 0.77" names the model once. The
        extractor attributes the first metric only; the F1 claim goes
        unchecked rather than being guessed. A false negative is acceptable
        here, a wrong attribution is not.
        """
        claims = extract_metric_claims(
            "The Random Forest model reported RMSE = 0.651 and F1 of 0.77."
        )
        assert [c.metric for c in claims] == ["rmse"]

    def test_a_sentence_without_a_value_yields_nothing(self) -> None:
        assert extract_metric_claims("The model reported a high AUC.") == []

    def test_related_work_style_attribution_to_a_person_is_not_a_model(self) -> None:
        assert extract_metric_claims(
            "The authors reported an AUC of 0.91 in their study."
        ) == []


class TestVerification:
    def test_the_right_model(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("XGBoost achieved an AUC of 0.812."), RESULTS
        )
        assert check.status == SUPPORTED

    def test_rounding_to_two_decimals_is_accepted(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("XGBoost achieved an AUC of 0.81."), RESULTS
        )
        assert check.status == SUPPORTED

    def test_somebody_elses_value_is_contradicted(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("Random Forest achieved an AUC of 0.812."), RESULTS
        )
        assert check.status == CONTRADICTED
        assert "XGBoost" in check.detail

    def test_an_invented_value_is_contradicted(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("XGBoost achieved an AUC of 0.955."), RESULTS
        )
        assert check.status == CONTRADICTED

    def test_an_unknown_model_is_unverifiable(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("CatBoost achieved an AUC of 0.812."), RESULTS
        )
        assert check.status == UNVERIFIABLE

    def test_a_metric_the_model_lacks_is_unverifiable(self) -> None:
        (check,) = verify_metric_claims(
            extract_metric_claims("XGBoost reported an RMSE of 0.612."), RESULTS
        )
        assert check.status == UNVERIFIABLE


class TestInvariant:
    def _run(self, tmp_path: Path, body: str) -> Path:
        (tmp_path / "paper.tex").write_text(PAPER % body, encoding="utf-8")
        (tmp_path / "results.json").write_text(json.dumps(RESULTS), encoding="utf-8")
        return tmp_path

    def test_a_misattribution_fires(self, tmp_path: Path) -> None:
        self._run(tmp_path, "Random Forest achieved an AUC of 0.812.")
        findings = check_metric_attribution(RunArtifacts(str(tmp_path)))
        assert [f.code for f in findings] == ["INV_METRIC_ATTRIBUTED_TO_WRONG_MODEL"]
        assert findings[0].severity == "critical"

    def test_the_evidence_names_both_values(self, tmp_path: Path) -> None:
        self._run(tmp_path, "Random Forest achieved an AUC of 0.812.")
        (finding,) = check_metric_attribution(RunArtifacts(str(tmp_path)))
        assert finding.evidence["printed"] == 0.812
        assert finding.evidence["artifact"] == 0.7902

    def test_a_correct_attribution_is_silent(self, tmp_path: Path) -> None:
        self._run(tmp_path, "XGBoost achieved an AUC of 0.812.")
        assert check_metric_attribution(RunArtifacts(str(tmp_path))) == []

    def test_no_results_is_silent(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text(
            PAPER % "Random Forest achieved an AUC of 0.812.", encoding="utf-8"
        )
        assert check_metric_attribution(RunArtifacts(str(tmp_path))) == []

    def test_the_check_is_registered(self) -> None:
        assert check_metric_attribution in CHECKS
