"""Phase 1j batch 46: the role test reads "exceeded" as it reads "exceeds".

Round 110's design look found that "students whose estimated propensity
exceeded 0.95" was read as an observed value and would be sent to the Writer,
while "exceeds 0.95" was kept as typed. Round 108's stop was this sentence in
the present tense: the Writer reworded the 0.95 away and the paper no longer
stated its common-support rule.
"""
from __future__ import annotations

import pytest

from src import number_keys as K

BOUND = {"results.engine.population.propensity_bound": {"kind": "bounded", "label": "", "rendered": ".95", "value": 0.95}}


def _role(sentence: str, number: str) -> str:
    at = sentence.rfind(number)
    return K.number_role(sentence, at, at + len(number))


@pytest.mark.parametrize(
    "sentence",
    [
        "Treated students whose estimated propensity exceeded 0.95 were set aside.",
        "Treated students whose estimated propensity exceeds 0.95 are set aside.",
        "No treated student may have a propensity that would exceed 0.95.",
    ],
)
def test_a_number_after_exceed_in_any_tense_is_a_rule(sentence: str) -> None:
    assert _role(sentence, "0.95") == "rule"


def test_the_past_tense_bound_is_read_against_the_recorded_bound() -> None:
    sentence = "Treated students whose estimated propensity exceeded 0.95 were set aside."
    at = sentence.rfind("0.95")
    offer = K.offered_keys(sentence, at, at + 4, BOUND)
    named = K.named_rule_keys(sentence, at, at + 4, BOUND)
    assert K.rule_number_verdict("0.95", offer, named)[0] == "verified"


def test_an_observed_value_with_no_comparison_word_stays_observed() -> None:
    assert _role("The estimated propensity of the median treated student was 0.62.", "0.62") == "observed"
