"""Batch 32: the sample-flow sentence's split clause stands after the clause whose count it divides.

The code-written sentence printed the train/test split last, whatever it
divided. In 23 of the 35 recorded Phase 1j sentences with a trimmed clause
the split, drawn before trimming, followed a trimmed count it does not sum
to: "11,469 remained after students outside the propensity-score overlap
region were trimmed; the sample was split into 9,374 training and 2,099
test students" (round 106; 9,374 + 2,099 = 11,473). The split clause now
stands after the last printed clause when it sums to that count; else
before the trimmed clause when it sums to the count of the clause printed
just before that, the trimmed clause then saying "of them"; else it is left
out. The placement is recorded in the notes, never in a sentence.
"""
from __future__ import annotations

HOST = "the host's count from the extraction (data_manifest.json, treatment_facts)"
BASE = "results.participant_flow.stages."


def _sentence(stages: dict, notes: dict | None = None):
    from src.fact_sheet import build_fact_sheet, sample_flow_sentence

    results = {"participant_flow": {"stages": stages}}
    facts = {fact.id: fact for fact in build_fact_sheet(results, {})}
    return sample_flow_sentence(results, facts, notes), facts


def _round_106() -> dict:
    return {
        "extract": {"n": 23503, "applicable": True, "source": HOST},
        "outcome_observed": {"n": 17335, "dropped": 6168, "applicable": True, "source": HOST},
        "treatment_observed": {
            "n": 14042, "dropped": 3293, "applicable": True, "source": HOST,
            "dropped_by_reason": [
                {"reason": "item legitimate skip or not applicable", "n": 1476},
                {"reason": "unit non-response", "n": 1426},
                {"reason": "missing", "n": 391},
            ],
        },
        "covariates_complete": {"n": 11473, "dropped": 2569, "applicable": True, "source": "data_report.analytic_n (complete-case restriction)"},
        "trimmed": {"n": 11469, "dropped": 4, "applicable": True, "source": "results.engine.population.n"},
        "split": {"n": 11473, "applicable": True, "source": "data_report.n_train + data_report.n_test", "train": 9374, "test": 2099, "total": 11473},
    }


def test_round_106_the_split_stands_before_the_trimmed_clause_whose_count_it_does_not_sum_to() -> None:
    notes: dict = {}
    sentence, _facts = _sentence(_round_106(), notes)
    covariates = "\\val{" + BASE + "covariates_complete.n} remained after \\val{" + BASE + "covariates_complete.dropped} students with a covariate that has no value were left out"
    split = "the sample was split into \\val{" + BASE + "split.train} training and \\val{" + BASE + "split.test} test students"
    trimmed = "\\val{" + BASE + "trimmed.n} of them remained after students outside the propensity-score overlap region were trimmed"
    assert covariates + "; " + split + "; " + trimmed + "." in sentence
    assert sentence.endswith(trimmed + ".")
    assert notes == {"sample_flow_split": "before the trimmed clause: it sums to the count of the clause printed just before that"}


def test_the_shape_before_batch_30_moves_the_split_after_the_outcome_clause() -> None:
    """22 of the 23 recorded sentences: the outcome clause, then a real trim."""
    stages = {
        "extract": {"n": 23503, "applicable": True, "source": "data_report.original_n"},
        "outcome_observed": {"n": 15518, "dropped": 7985, "applicable": True, "source": "data_report.analytic_n (defined on a non-missing outcome)"},
        "trimmed": {"n": 15514, "dropped": 4, "applicable": True, "source": "results.engine.population.n"},
        "split": {"n": 15518, "applicable": True, "train": 12358, "test": 3160, "total": 15518},
    }
    notes: dict = {}
    sentence, _facts = _sentence(stages, notes)
    assert sentence.index("the sample was split into") < sentence.index("of them remained after students outside")
    assert ("remained after data preparation, which excludes students with a missing outcome; the sample was split into") in sentence
    assert notes["sample_flow_split"].startswith("before the trimmed clause")


def test_a_split_equal_to_the_trimmed_count_with_nobody_trimmed_is_as_before() -> None:
    """The shape of all 37 recorded flows whose split equals the trimmed count."""
    stages = _round_106()
    stages["trimmed"] = {"n": 11473, "dropped": 0, "applicable": True, "source": "results.engine.population.n"}
    notes: dict = {}
    sentence, _facts = _sentence(stages, notes)
    assert sentence.endswith(
        "\\val{" + BASE + "trimmed.n} remained after students outside the propensity-score overlap region were trimmed; "
        "the sample was split into \\val{" + BASE + "split.train} training and \\val{" + BASE + "split.test} test students."
    )
    assert notes["sample_flow_split"].startswith("after the last printed clause")


def test_with_no_trimming_a_split_that_matches_no_printed_count_is_left_out() -> None:
    stages = {
        "extract": {"n": 23503, "applicable": True, "source": "data_report.original_n"},
        "outcome_observed": {"n": 17335, "dropped": 6168, "applicable": True, "source": "data_report.n_outcome_observed"},
        "split": {"n": 13925, "applicable": True, "train": 11140, "test": 2785, "total": 13925},
    }
    notes: dict = {}
    sentence, _facts = _sentence(stages, notes)
    assert "the sample was split into" not in sentence
    assert notes["sample_flow_split"].startswith("left out: training plus test is 13925")
    # A split that sums to the last printed count stands last, as before.
    stages["split"] = {"n": 17335, "applicable": True, "train": 13868, "test": 3467, "total": 17335}
    sentence, _facts = _sentence(stages)
    assert sentence.endswith("\\val{" + BASE + "split.test} test students.")


def test_a_split_equal_only_to_a_stage_the_sentence_does_not_print_is_left_out() -> None:
    stages = _round_106()
    stages["split"] = {"n": 14042, "applicable": True, "train": 11234, "test": 2808, "total": 14042}
    stages["covariates_complete"] = dict(stages["covariates_complete"], n=11000, dropped=3042)
    notes: dict = {}
    sentence, _facts = _sentence(stages, notes)
    assert "the sample was split into" not in sentence
    assert notes["sample_flow_split"].startswith("left out")


def test_folds_and_psychometric_flows_print_no_split_clause() -> None:
    stages = {
        "extract": {"n": 23503, "applicable": True, "source": "data_report.original_n"},
        "outcome_observed": {"n": 17335, "applicable": True, "source": "data_report.n_outcome_observed"},
        "split": {"applicable": True, "kind": "folds", "folds": 5},
    }
    notes: dict = {}
    sentence, _facts = _sentence(stages, notes)
    assert "split into" not in sentence and notes == {}
    stages["split"] = {"applicable": False, "source": "not applicable"}
    sentence, _facts = _sentence(stages, notes)
    assert "split into" not in sentence and notes == {}


def test_the_notes_go_to_the_record_and_never_into_the_sentences_the_writer_is_shown() -> None:
    from src import numbers as numbers_mod
    from src.fact_sheet import code_sentences, code_sentences_block

    results = {"participant_flow": {"stages": _round_106()}}
    entries = numbers_mod.inventory(results, {})
    notes: dict = {}
    sentences = code_sentences(results, {}, entries, "", notes=notes)
    assert "sample_flow" in sentences
    assert notes == {"sample_flow_split": "before the trimmed clause: it sums to the count of the clause printed just before that"}
    assert "sample_flow_split" not in sentences
    block = code_sentences_block(sentences)
    assert "left out: training plus test" not in block and "before the trimmed clause: it sums" not in block
    # Without a notes dictionary the sentences are the same.
    assert code_sentences(results, {}, entries, "") == sentences


def test_facts_that_carry_no_value_keep_the_old_order() -> None:
    """A caller that gives keys only (as two older tests do) gets the sentence as before."""
    from src.fact_sheet import sample_flow_sentence

    results = {"participant_flow": {"stages": _round_106()}}
    known = {BASE + key: object() for key in (
        "extract.n", "outcome_observed.n", "treatment_observed.n", "trimmed.n", "split.train", "split.test",
    )}
    notes: dict = {}
    sentence = sample_flow_sentence(results, known, notes)
    assert sentence.endswith("training and \\val{" + BASE + "split.test} test students.")
    assert notes == {"sample_flow_split": "after the last printed clause (the counts were not given)"}
