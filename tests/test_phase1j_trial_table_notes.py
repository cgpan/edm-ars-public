"""The fix trial (2026-11-10), repair 3: two table notes printed an analysis key.

The balance table's note ended "... comparison units (M2)." and the estimates
table's note said "The additive-model row is the M1_additive sensitivity".
Both are written by the table builder, not by a model. identifier_in_display
flagged the second in every causal run of rounds 1 and 2 (8 findings), and
round 2's falsifier read both as pipeline identifiers in a released paper.

The notes now name the method by the label its row has in the estimates
table. The check is unchanged.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import table_checks, tables  # noqa: E402

LABELS = {"X1SES": "Socioeconomic status", "X1TXMTSCOR": "Mathematics score"}
#: An estimator key as the analysis stores it: M2, M10, M1_additive.
KEY = re.compile(r"\bM\d{1,2}(?:_[A-Za-z0-9_]+)?\b")


def _estimate(point: float, n_control: int, **extra) -> dict:
    return {
        "point_estimate": point, "se": 0.007, "ci_lower": point - 0.014,
        "ci_upper": point + 0.014, "n_treated": 2765, "n_control": n_control,
        "estimand": "ATT", **extra,
    }


def _results(balance_key: str = "M2", *, additive: bool = True) -> dict:
    estimates = {
        "M1": _estimate(0.044, 13624),
        "M2": _estimate(0.085, 1600),
        "M3": _estimate(0.084, 13624),
    }
    if additive:
        estimates["M1_additive"] = _estimate(
            0.068, 13624,
            method_name=(
                "M1_additive additive regression adjustment (single outcome model;"
                " variance-weighted average effect; sensitivity, never the headline)"
            ),
        )
    if balance_key not in estimates:
        estimates[balance_key] = _estimate(0.05, 9000)
    return {
        "estimand": "ATT",
        "estimates": estimates,
        "balance_diagnostics": {balance_key: {
            "pre_adjustment_smd": {"X1SES": 0.73, "X1TXMTSCOR": 1.45},
            "post_adjustment_smd": {"X1SES": 0.02, "X1TXMTSCOR": 0.03},
            "smd_max_pre": 1.45, "smd_max_post": 0.03,
        }},
    }


def _sample_note(table: dict) -> str:
    return next(note for note in table["notes"] if note.startswith("Matched/weighted"))


def test_the_balance_note_names_the_method_by_its_reader_label() -> None:
    table = tables._build_balance(_results("M2"), {}, LABELS, "causal")
    # Counts are written the way every table writes them: "2{,}765" in LaTeX.
    assert _sample_note(table) == (
        "Matched/weighted sample: 2{,}765 treated and 1{,}600 comparison units"
        " (Propensity-score matching)."
    )
    weighted = tables._build_balance(_results("M3"), {}, LABELS, "causal")
    assert _sample_note(weighted).endswith("(Inverse-probability weighting).")


def test_the_balance_note_is_the_label_of_the_estimates_table_row() -> None:
    results = _results("M2")
    note = _sample_note(tables._build_balance(results, {}, LABELS, "causal"))
    estimates = tables._build_estimates(results, {}, LABELS, "causal")
    row_labels = [row[0] for row in estimates["rows"]]
    assert "Propensity-score matching" in row_labels
    assert "(Propensity-score matching)" in note


def test_a_method_the_registry_cannot_name_is_not_named_by_its_key() -> None:
    table = tables._build_balance(_results("M12"), {}, LABELS, "causal")
    note = _sample_note(table)
    assert note == (
        "Matched/weighted sample: 2{,}765 treated and 9{,}000 comparison units."
    )
    assert KEY.search(note) is None


def test_the_estimates_note_names_the_additive_row_without_its_key() -> None:
    table = tables._build_estimates(_results(), {}, LABELS, "causal")
    note = next(note for note in table["notes"] if "additive" in note)
    assert note == (
        "The additive regression-adjustment row is a sensitivity analysis: its"
        " treatment coefficient is a variance-weighted average of arm-specific"
        " effects, not the target estimand, and it is not a headline estimate."
    )
    assert "Additive regression adjustment (sensitivity)" in [
        row[0] for row in table["rows"]
    ]
    plain = tables._build_estimates(_results(additive=False), {}, LABELS, "causal")
    assert not any("additive" in note for note in plain["notes"])


def test_no_note_of_either_table_prints_an_estimator_key() -> None:
    results = _results()
    for table in (
        tables._build_balance(results, {}, LABELS, "causal"),
        tables._build_estimates(results, {}, LABELS, "causal"),
    ):
        text = " ".join(table["notes"])
        assert KEY.search(text) is None, text
        # The release check's own reader of a display string finds nothing.
        assert table_checks._identifier_matches(text, []) == [], text


def test_the_check_still_reads_the_old_note_as_a_result_key() -> None:
    old = (
        "Target estimand: ATT. The additive-model row is the M1_additive"
        " sensitivity: its treatment coefficient is a variance-weighted average."
    )
    assert ("result key", "M1_additive") in table_checks._identifier_matches(old, [])


def test_the_key_test_knows_a_key_from_a_label() -> None:
    for key in ("M2", "M10", "M1_additive", " M3 "):
        assert tables._is_estimator_key(key)
    for label in ("Propensity-score matching", "AIPW / TMLE", "Method M2", "", None):
        assert not tables._is_estimator_key(label)


# The fresh-context review of 2026-11-10, finding 5: the label producer has
# already turned the underscores of a key it cannot name into spaces, so the
# key test never saw "M2_caliper"; the note printed "(M2 caliper)".

@pytest.mark.parametrize("balance_key", [
    "M2_caliper", "M12_trimmed_weights", "M7_x", "M2_caliper_0.2", "M3_ipw-trim(1%)",
    "M2b", "M2.5", "M2:caliper", "M123_x",
])
def test_a_suffixed_key_the_registry_cannot_name_is_not_named_either(
    balance_key: str,
) -> None:
    results = _results(balance_key)
    results["balance_diagnostics"] = {balance_key: results["balance_diagnostics"][balance_key]}
    for name in ("M2", "M3", "M1"):            # so the fallback loop picks the key
        assert name not in results["balance_diagnostics"]
    table = tables._build_balance(results, {}, LABELS, "causal")
    note = _sample_note(table)
    assert note == (
        "Matched/weighted sample: 2{,}765 treated and 9{,}000 comparison units."
    )
    assert KEY.search(note) is None
    assert re.search(r"\bM\d", note) is None


def test_the_key_test_reads_the_spaced_form_of_a_key_as_a_key() -> None:
    from src import reader_labels

    for key in ("M2_caliper", "M12_trimmed_weights", "M2_caliper_0.2"):
        label = reader_labels.estimator_label(key, None)
        assert "_" not in label                # the producer's spaced form
        assert tables._is_estimator_key(label)
    for label in ("M2x", "M2b", "M2.5", "M2:caliper", "M123 caliper"):
        assert tables._is_estimator_key(label)
    for label in ("Propensity-score matching", "Method M2", "Matching (M2)",
                  "MM2 caliper", "Matching", "M-estimation", "Mixed model",
                  "AIPW / TMLE", "Additive regression adjustment (sensitivity)"):
        assert not tables._is_estimator_key(label)


def test_a_named_method_is_still_named_in_the_note() -> None:
    note = _sample_note(tables._build_balance(_results("M2"), {}, LABELS, "causal"))
    assert note.endswith(" comparison units (Propensity-score matching).")
