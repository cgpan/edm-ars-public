"""Comparative claims checked against the artifact (audit section 7).

The numeric half of the claims ledger existed; the comparative sentence did
not. "XGBoost outperformed the baseline" contains no numeral, so nothing
checked it -- and it can be false while every number in the paper is right.
"""
from __future__ import annotations

from src.claims import (
    CONTRADICTED,
    SUPPORTED,
    UNVERIFIABLE,
    extract_comparative_claims,
    summarise,
    verify_comparative_claims,
)

RESULTS = {
    "primary_metric": "AUC",
    "all_models": {
        "XGBoost": {"auc": 0.812},
        "RandomForest": {"auc": 0.790},
        "LogisticRegression": {"auc": 0.760},
        "StackingEnsemble": {"auc": 0.805},
    },
}


class TestExtraction:
    def test_a_plain_comparative_sentence(self) -> None:
        (claim,) = extract_comparative_claims("XGBoost outperformed Random Forest.")
        assert claim.subject == "XGBoost"
        assert claim.object == "Random Forest"
        assert claim.better is True

    def test_a_two_word_model_name_is_kept_whole(self) -> None:
        # The bug this pins: a lazy pattern captured "Random", the claim then
        # matched no model, and it was reported unverifiable.
        (claim,) = extract_comparative_claims("XGBoost beat Random Forest.")
        assert claim.object == "Random Forest"

    def test_a_trailing_clause_is_not_part_of_the_name(self) -> None:
        (claim,) = extract_comparative_claims(
            "XGBoost outperformed Random Forest on the held-out test set."
        )
        assert claim.object == "Random Forest"

    def test_a_worse_than_sentence_is_directional(self) -> None:
        (claim,) = extract_comparative_claims("Logistic Regression was worse than XGBoost.")
        assert claim.better is False

    def test_ordinary_prose_yields_nothing(self) -> None:
        assert extract_comparative_claims(
            "The analysis used a held-out test set and 5-fold cross-validation."
        ) == []

    def test_lowercase_nouns_are_not_models(self) -> None:
        assert extract_comparative_claims("the model outperformed the baseline") == []

    def test_latex_commands_do_not_break_the_sentence(self) -> None:
        text = (
            "XGBoost outperformed Random Forest~\\citep{smith2020} on the "
            "held-out set."
        )
        claims = extract_comparative_claims(text)
        assert claims and claims[0].object == "Random Forest"


class TestVerification:
    def test_a_supported_claim(self) -> None:
        claims = extract_comparative_claims("XGBoost outperformed Random Forest.")
        (check,) = verify_comparative_claims(claims, RESULTS)
        assert check.status == SUPPORTED
        assert check.metric == "auc"

    def test_a_contradicted_claim(self) -> None:
        claims = extract_comparative_claims("Random Forest outperformed XGBoost.")
        (check,) = verify_comparative_claims(claims, RESULTS)
        assert check.status == CONTRADICTED
        assert "RandomForest" in check.detail

    def test_a_lower_is_better_metric(self) -> None:
        results = {
            "primary_metric": "RMSE",
            "all_models": {
                "XGBoost": {"rmse": 0.61},
                "RandomForest": {"rmse": 0.65},
            },
        }
        supported = verify_comparative_claims(
            extract_comparative_claims("XGBoost outperformed Random Forest."), results
        )
        assert supported[0].status == SUPPORTED
        contradicted = verify_comparative_claims(
            extract_comparative_claims("Random Forest outperformed XGBoost."), results
        )
        assert contradicted[0].status == CONTRADICTED

    def test_a_tie_cannot_support_a_direction(self) -> None:
        results = {
            "primary_metric": "AUC",
            "all_models": {"XGBoost": {"auc": 0.8}, "StackingEnsemble": {"auc": 0.8}},
        }
        claims = extract_comparative_claims("XGBoost outperformed StackingEnsemble.")
        (check,) = verify_comparative_claims(claims, results)
        assert check.status == CONTRADICTED

    def test_an_unknown_model_is_unverifiable_not_supported(self) -> None:
        claims = extract_comparative_claims("XGBoost outperformed MagicNet.")
        (check,) = verify_comparative_claims(claims, RESULTS)
        assert check.status == UNVERIFIABLE
        assert "MagicNet" in check.detail

    def test_no_models_means_unverifiable(self) -> None:
        claims = extract_comparative_claims("XGBoost outperformed Random Forest.")
        (check,) = verify_comparative_claims(claims, {"all_models": {}})
        assert check.status == UNVERIFIABLE

    def test_model_lookup_ignores_case_and_punctuation(self) -> None:
        claims = extract_comparative_claims("Xgboost outperformed Random Forest.")
        (check,) = verify_comparative_claims(claims, RESULTS)
        assert check.status == SUPPORTED

    def test_summary_separates_the_three_states(self) -> None:
        claims = extract_comparative_claims(
            "XGBoost outperformed Random Forest. Random Forest beat XGBoost. "
            "XGBoost surpassed MagicNet."
        )
        summary = summarise(verify_comparative_claims(claims, RESULTS))
        assert summary["counts"][SUPPORTED] == 1
        assert summary["counts"][CONTRADICTED] == 1
        assert summary["counts"][UNVERIFIABLE] == 1
        assert summary["contradicted"][0]["subject"] == "Random Forest"
