r"""Phase 1d integration fixes found by the first smoke gate.

Three defects the first pipeline smoke runs exposed:

* the abstract bare-numeral guard counted a numeral inside LaTeX math
  ("pseudo-$R^2$") and failed the Writer closed -> the whole psychometrics
  cell shipped a stub;
* primary_estimate_present() only recognised a handful of estimate-key names,
  so a complete x4college ATE in "point_estimate" and the ITR policy value in
  "policy_value" were both read as "no primary estimate";
* a runtime consistency rewrite could splice LaTeX that does not compile
  (the released PDF failed with "File ended while scanning use of
  \caption@xdblarg"); rewrites are now syntax-checked and rolled back.

These are regression tests for those three, plus the figure-contract change
that stops cross-figure prose from being read as a caption mismatch.
"""
from __future__ import annotations

from pathlib import Path

from src.decisions import primary_estimate_present
from src.figure_contract import reconcile_figures
from src.finalize import _latex_safe_sentence
from src.numbers import abstract_bare_numeral_findings


# ---------------------------------------------------------------------------
# 1. math is notation, not a typed study numeral
# ---------------------------------------------------------------------------


def test_abstract_with_math_numeral_is_not_a_bare_numeral() -> None:
    tex = (
        "\\begin{abstract}"
        "The model fits poorly: every McFadden delta pseudo-$R^2$ stayed low, "
        "and the two-factor solution did not hold. "
        "\\end{abstract}"
    )
    assert abstract_bare_numeral_findings(tex) == []


def test_abstract_with_a_typed_study_number_still_fires() -> None:
    tex = (
        "\\begin{abstract}"
        "We analysed 17,335 students and found an AUC of .79. "
        "\\end{abstract}"
    )
    findings = abstract_bare_numeral_findings(tex)
    assert findings, "a bare typed numeral in the abstract must still be caught"


# ---------------------------------------------------------------------------
# 2. primary estimates named by the causal/prediction helpers
# ---------------------------------------------------------------------------


def test_point_estimate_counts_as_a_primary_estimate() -> None:
    results = {
        "estimates": {
            "M1": {
                "method_name": "regression adjustment",
                "point_estimate": 0.024,
                "se": 0.007,
            }
        }
    }
    assert primary_estimate_present(results) is True


def test_policy_value_counts_as_a_primary_estimate() -> None:
    results = {
        "estimates": {
            "M7": {
                "method_name": "cross-fitted policy value",
                "policy_value": 0.76,
                "value_gain_vs_best_constant": -0.002,
            }
        }
    }
    assert primary_estimate_present(results) is True


def test_empty_estimates_still_mean_no_primary_estimate() -> None:
    assert primary_estimate_present({"estimates": {}}) is False
    assert primary_estimate_present({}) is False


# ---------------------------------------------------------------------------
# 3. a consistency rewrite must be LaTeX-safe
# ---------------------------------------------------------------------------


def test_safe_sentence_is_accepted() -> None:
    assert _latex_safe_sentence("The calibrated result holds (n = 3{,}462).")


def test_unescaped_percent_is_rejected() -> None:
    assert not _latex_safe_sentence("The share rose to 98% of the sample.")


def test_escaped_percent_and_braces_are_accepted() -> None:
    assert _latex_safe_sentence("The share rose to 98\\% of the sample.")


def test_unbalanced_braces_are_rejected() -> None:
    assert not _latex_safe_sentence("The model {StackingEnsemble is best.")


# ---------------------------------------------------------------------------
# 4. figure captions, not cross-figure prose, carry the caption contract
# ---------------------------------------------------------------------------


def test_prose_about_another_figure_is_not_a_caption_mismatch() -> None:
    paper = (
        "\\begin{figure}\\centering"
        "\\includegraphics{calibration_curve.png}"
        "\\caption{Calibration curve for the RandomForest.}"
        "\\label{fig:calibration_curve}\\end{figure}"
        "\\begin{figure}\\centering"
        "\\includegraphics{confusion_matrix.png}"
        "\\caption{Confusion matrix for the RandomForest.}"
        "\\label{fig:confusion_matrix}\\end{figure}"
        "Figure~\\ref{fig:calibration_curve} shows calibration; the "
        "confusion matrix in Figure~\\ref{fig:confusion_matrix} follows."
    ).replace('"', "")
    sidecars = [
        {
            "file": "calibration_curve.png",
            "model": "RandomForest",
            "estimand": "calibration_curve",
            "binning": {"scheme": "equal_width", "n_bins": 10},
            "values": [{"predicted": 0.1, "observed": 0.1}],
            "recorded": True,
            "source": "analyst_metadata",
        },
        {
            "file": "confusion_matrix.png",
            "model": "RandomForest",
            "estimand": "confusion_matrix",
            "binning": {"scheme": "none", "n_bins": None},
            "values": None,
            "recorded": True,
            "source": "analyst_metadata",
        },
    ]
    findings = reconcile_figures(
        sidecars, paper, {"all_models": {"RandomForest": {}}, "best_model": "RandomForest"}
    )
    estimand = [f for f in findings if f.get("kind") == "estimand"]
    assert estimand == [], estimand

# ---------------------------------------------------------------------------
# 5. pcc_07 recognises a graded-response calibration as the ordinal analysis
# ---------------------------------------------------------------------------


def test_graded_response_result_satisfies_the_ordinal_commitment() -> None:
    from src.spec_contract import unsupported_commitments

    question = (
        "Is the scale internally consistent, and does a single-factor model "
        "reproduce its covariance structure (MLR for the 4-point ordinal items)?"
    )
    results = {
        "measurement_results": {
            "P4_grm": {
                "discrimination": [1.2, 0.9],
                "thresholds": [[-1.0, 0.2, 1.4]],
                "marginal_reliability": 0.82,
            }
        }
    }
    assert unsupported_commitments(question, results) == []

def test_abstract_notation_and_p_thresholds_are_not_bare_numerals() -> None:
    tex = (
        "\\begin{abstract}"
        "Fit is reported as delta-R\\textsuperscript{2} and the joint rule "
        "requires p < .01; we analysed \\val{data_report.analytic_n} students. "
        "\\end{abstract}"
    )
    assert abstract_bare_numeral_findings(tex) == []
