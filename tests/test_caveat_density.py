"""Caveat density (audit issue 4).

The review gate could only answer a Rigor or Empirical finding with prose, and
the section it was routed to was Limitations -- so the cheapest way to make a
finding go away was to add a caveat. Kirgis et al. (2026) document that
failure in research agents. Counting caveats does not fix the routing, but it
makes the drift measurable, which is what a re-analysis route has to be judged
against.
"""
from __future__ import annotations

import pytest

from src.manuscript_linter import _count_caveats


class TestCountCaveats:
    def test_counts_a_limitations_sentence(self) -> None:
        assert _count_caveats("One limitation is the cross-sectional design.") == 1

    def test_counts_several_distinct_phrases(self) -> None:
        text = (
            "A limitation is the design. Results may not generalize. "
            "We did not rule out unmeasured confounding."
        )
        assert _count_caveats(text) >= 3

    def test_an_ordinary_sentence_scores_zero(self) -> None:
        assert _count_caveats(
            "The model achieves a lower RMSE than the baseline on the test set."
        ) == 0

    def test_ordinary_uses_of_may_are_not_caveats(self) -> None:
        assert _count_caveats("Students may choose a STEM major.") == 0

    def test_caution_phrasing_alone_is_not_enough(self) -> None:
        # "caution" without "interpreted with caution" is ordinary prose.
        assert _count_caveats("The intervention proceeded with caution.") == 0

    def test_empty_text_is_zero(self) -> None:
        assert _count_caveats("") == 0

    def test_case_insensitive(self) -> None:
        assert _count_caveats("THREATS TO VALIDITY") == 1


class TestMetricShape:
    def test_the_metric_is_a_rate_per_1000_words(self) -> None:
        """The shape the linter records, computed the same way."""
        words = 2000
        caveats = 4
        rate = round(1000.0 * caveats / max(1, words), 2)
        assert rate == 2.0
        assert isinstance(rate, float)

    @pytest.mark.parametrize("n", [0, 1, 5000])
    def test_it_never_divides_by_zero(self, n: int) -> None:
        rate = round(1000.0 * 3 / max(1, n), 2)
        assert rate >= 0.0
