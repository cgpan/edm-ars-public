"""Phase 1j batch 42: the number rule's role test reaches the thresholds it missed.

Round 109's design look found thresholds the role test read as observed
values, so batch 40 still sent them to the Writer to reword: comparisons in
words and signs ("less than .01", "p < .05"), the settings a rule is applied
at ("trimmed at 0.95", "a caliper of 0.0282"), and a number named as a rule
after it (".90 as an adequate floor"). On the 67 recorded step-05 texts the
widened test reads 7 more numbers as thresholds (154 of 284, from 147), all of
them rules or settings.

What it does not reach (the second look, on the three cells' 20 recorded
texts): 31 numbers are still sent, 23 of them thresholds, conventions or
settings in phrasings words alone cannot tell from results ("not fixed at
0.50", "The conventional threshold is 0.10", ".05 marking a large effect",
"the .01 significance level", "C = 1.0", a grid "from 1.0 to 3.0"). Round
109's checks print each sent number with threshold words near it.
"""
from __future__ import annotations

import pytest

from src.number_keys import number_role

CASES = [
    ("Every item had overall p-values less than .01 in the sex facet.", ".01", "rule"),
    ("The overall test has p < .01 and a change of at least .02.", ".01", "rule"),
    ("Propensity scores were trimmed at 0.95 on both arms.", "0.95", "rule"),
    ("Each treated student was matched within a caliper of 0.0282 on the propensity score.", "0.0282", "rule"),
    ("CFI and TLI at or above .95, with .90 as an adequate floor for TLI.", ".90", "rule"),
    # Not thresholds: an observed value, and one whose words cannot tell.
    ("The AUC was .80 for the stacking ensemble.", ".80", "observed"),
    ("An SMD of 0.10 is conventionally adequate.", "0.10", "observed"),
    # Results named after them stay observed (the batch's second look).
    ("The largest propensity was 0.94 as the maximum of the sample.", "0.94", "observed"),
    ("The interval reached .91 as the upper limit.", ".91", "observed"),
]


@pytest.mark.parametrize("sentence,number,role", CASES)
def test_the_role_test_reads_comparisons_settings_and_named_floors_as_rules(sentence: str, number: str, role: str) -> None:
    at = sentence.rfind(number)
    assert number_role(sentence, at, at + len(number)) == role
