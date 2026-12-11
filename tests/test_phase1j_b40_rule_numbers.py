"""Phase 1j batch 40: the number rule leaves a threshold it cannot key.

Round 108 stopped on three sentences the rule reworded: the engine's 0.95
propensity cap was reworded away (the paper states that part of its
common-support rule nowhere), and the default .50 threshold became "a fixed
threshold" and "a fixed cutoff" twice, false in a paper with its own fixed
threshold. All three numbers state a rule, and no key was offered for any.
Now a number whose role is "rule" is kept as typed, unless a rule key the
sentence names prints another value (docs/b40_design.md in the builder's
folder).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src import finalize as F
from src.number_keys import named_rule_keys, offered_keys, rule_number_verdict

#: Round 108's three sentences, as its step-05 texts hold them (the
#: self-efficacy run's, and the prediction run's two).
R1 = (
    "The common-support rule discards treated students whose propensity score exceeds 0.95 "
    "or exceeds the largest control propensity score; under that rule "
    "\\val{results.engine.population.n_dropped} treated student was dropped, leaving "
    "\\val{results.engine.population.n} students in the estimation population, of whom "
    "\\val{results.engine.population.n_treated} are treated and "
    "\\val{results.engine.population.n_control} are control."
)
R2 = (
    "Predicted probabilities are reported on a calibrated scale, with the calibrator fitted on "
    "out-of-fold training predictions and the classification threshold chosen separately, because "
    "class weighting distorts raw model outputs and a fixed threshold of .50 is not defensible at "
    "this base rate."
)
R3 = (
    "A fixed threshold of .50 is not defensible at this base rate: with roughly seven positive cases "
    "for every negative one, a .50 cutoff labels almost every student positive and reports a "
    "sensitivity that says nothing about the model."
)
BOUND_KEY = "results.engine.population.propensity_bound"


def _numbers(entries: dict[str, str]) -> str:
    lines = []
    for key, rendered in entries.items():
        lines.append("% " + key + "  [general]  (" + key + ")")
        lines.append("\\expandafter\\newcommand\\csname num@" + key + "\\endcsname{" + rendered + "}")
    return "\n".join(lines) + "\n"


class _Recorder:
    """Stands in for the Writer's turn: records what it is sent, changes nothing."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, list[str]]] = []

    def __call__(self, sentence, rel_spans, offers, budget, entries=None, superseded=None) -> dict[str, Any]:
        self.sent.append((sentence, [sentence[a:b] for a, b in rel_spans]))
        return {"outcome": "keyed", "text": sentence, "choices": {}, "keys": {}, "calls": 1, "reasons": [], "marks": []}


def _run(tmp_path: Path, body: str, numbers: dict[str, str]) -> tuple[str, dict, _Recorder]:
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    (out / "numbers.tex").write_text(_numbers(numbers), encoding="utf-8")
    tex = "\\begin{document}\n\n" + body + "\n\n\\end{document}\n"
    (out / "paper.tex").write_text(tex, encoding="utf-8")
    recorder = _Recorder()
    new_tex, record = F._apply_prose_decimal_rule(tex, str(out), {}, None, lambda _m: None, rewrite_numbers=recorder)
    return new_tex, record, recorder


def test_the_default_threshold_is_kept_as_typed_and_never_sent(tmp_path: Path) -> None:
    tex, record, recorder = _run(tmp_path, R2 + " " + R3, {"results.all_models.Logit.auc": ".71"})
    assert recorder.sent == []
    assert R2 in tex and R3 in tex
    kept = record["kept_rule_numbers"]
    assert [item["number"] for item in kept] == [".50", ".50", ".50"]
    assert all(item["verdict"] == "unverified" for item in kept)
    assert record["deleted"] == 0 and record["left_without_turn"] == []


def test_the_propensity_cap_is_kept_and_verified_by_the_engine_key(tmp_path: Path) -> None:
    numbers = {"results.engine.population.n": "14{,}042", BOUND_KEY: "0.95"}
    tex, record, recorder = _run(tmp_path, R1, numbers)
    assert recorder.sent == [] and R1 in tex
    assert record["kept_rule_numbers"][0]["verdict"] == "verified"
    assert record["kept_rule_numbers"][0]["key"] == BOUND_KEY


def test_a_cap_the_record_states_otherwise_is_kept_and_recorded_as_differing(tmp_path: Path) -> None:
    # Not sent: the host cannot tell a misstated rule from a contrast with a
    # convention (the replay on the recorded texts), so the readers decide.
    numbers = {"results.engine.population.n": "14{,}042", BOUND_KEY: "0.95"}
    body = R1.replace("0.95", "0.90")
    tex, record, recorder = _run(tmp_path, body, numbers)
    assert recorder.sent == [] and body in tex
    kept = record["kept_rule_numbers"]
    assert [(item["number"], item["verdict"]) for item in kept] == [("0.90", "differs")]
    assert kept[0]["named"] == [{"key": BOUND_KEY, "rendered": "0.95"}]


def test_the_conventional_threshold_set_against_the_run_s_own_is_kept(tmp_path: Path) -> None:
    # Round 1's prediction paper, recorded: the run's own threshold (0.86) is
    # a rule key the sentence names; the .50 it argues against is kept.
    sentence = (
        "The threshold of \\val{results.decision_threshold.threshold}, chosen by Youden's criterion on "
        "training data, is the point at which a counselor would act; a threshold of 0.50 would classify "
        "almost every student as likely to apply."
    )
    numbers = {"results.decision_threshold.threshold": "0.86"}
    tex, record, recorder = _run(tmp_path, sentence, numbers)
    assert recorder.sent == [] and sentence in tex
    assert [(item["number"], item["verdict"]) for item in record["kept_rule_numbers"]] == [("0.50", "differs")]


class _Failing(_Recorder):
    """A Writer whose every turn is refused: the rule deletes after failure."""

    def __call__(self, sentence, rel_spans, offers, budget, entries=None, superseded=None) -> dict[str, Any]:
        self.sent.append((sentence, [sentence[a:b] for a, b in rel_spans]))
        return {"outcome": "failed", "text": "", "choices": {}, "keys": {}, "calls": 1, "reasons": ["refused"], "marks": []}


def test_an_observed_number_beside_a_kept_threshold_of_the_same_digits_is_handled_as_before(tmp_path: Path) -> None:
    # The review of batch 40: the deletion pass skipped any number whose
    # digits matched a kept threshold in its sentence, so a refused observed
    # .80 stood. Now only the threshold's own place is skipped.
    body = "The AUC was .80 for the stacking ensemble, just at the conventional floor of .80 for screening use."
    out = tmp_path / "run"
    out.mkdir()
    (out / "numbers.tex").write_text(_numbers({"results.all_models.Logit.auc": ".71"}), encoding="utf-8")
    tex = "\\begin{document}\n\n" + body + " The model was kept.\n\n\\end{document}\n"
    (out / "paper.tex").write_text(tex, encoding="utf-8")
    failing = _Failing()
    new_tex, record = F._apply_prose_decimal_rule(tex, str(out), {}, None, lambda _m: None, rewrite_numbers=failing)
    assert [numbers_sent for _s, numbers_sent in failing.sent] == [[".80"]]
    assert "The AUC was .80" not in new_tex and "The model was kept." in new_tex
    assert record["deleted_after_failure"] == 1
    assert record["kept_rule_numbers"][0]["sentence_deleted"] is True


def test_a_refused_observed_number_after_a_kept_threshold_still_deletes_its_sentence(tmp_path: Path) -> None:
    # The second look at batch 40: the audit keeps one finding per sentence
    # (its first decimal), here the kept threshold, so the sentence stood
    # although its observed number's turn was refused.
    body = "Balance was judged against the conventional 0.10 threshold, and the largest difference after matching was 0.031."
    out = tmp_path / "run"
    out.mkdir()
    (out / "numbers.tex").write_text(_numbers({"results.all_models.Logit.auc": ".71"}), encoding="utf-8")
    tex = "\\begin{document}\n\n" + body + " The model was kept.\n\n\\end{document}\n"
    (out / "paper.tex").write_text(tex, encoding="utf-8")
    failing = _Failing()
    new_tex, record = F._apply_prose_decimal_rule(tex, str(out), {}, None, lambda _m: None, rewrite_numbers=failing)
    assert [numbers_sent for _s, numbers_sent in failing.sent] == [["0.031"]]
    assert "Balance was judged" not in new_tex and "The model was kept." in new_tex
    assert record["deleted_after_failure"] == 1
    assert record["kept_rule_numbers"][0]["sentence_deleted"] is True


def test_an_observed_number_beside_a_threshold_with_no_turn_is_listed(tmp_path: Path, monkeypatch) -> None:
    # The cap leaves the second sentence's observed number without a turn:
    # it is listed as left without a turn, its threshold kept.
    monkeypatch.setattr(F, "NUMBER_RULE_MAX_CALLS", 1)
    body = (
        "Loadings dropped by .04 on every item. Balance was judged against the conventional 0.10 "
        "threshold, and the largest difference after matching was 0.031."
    )
    tex, record, recorder = _run(tmp_path, body, {"results.all_models.Logit.auc": ".71"})
    assert record["cap_reached"] is True
    assert [item["number"] for item in record["kept_rule_numbers"]] == ["0.10"]
    assert any("Balance was judged" in str(item) for item in record["left_without_turn"])


def test_a_threshold_after_the_call_cap_is_still_kept(tmp_path: Path, monkeypatch) -> None:
    # The first sentence spends the one call; the second meets the cap; the
    # third holds only a threshold. The first cut stopped the loop at the cap,
    # so the third was listed as left without a turn and never kept.
    monkeypatch.setattr(F, "NUMBER_RULE_MAX_CALLS", 1)
    body = (
        "Loadings dropped by .04 on every item. Residuals averaged .03 for all items. "
        "Fit is judged against a comparative fit index of at least .95 here."
    )
    tex, record, recorder = _run(tmp_path, body, {"results.all_models.Logit.auc": ".71"})
    assert record["cap_reached"] is True
    assert [item["number"] for item in record["kept_rule_numbers"]] == [".95"]
    assert not any(".95" in str(item) for item in record["left_without_turn"])


def test_only_the_observed_number_of_a_mixed_sentence_is_marked(tmp_path: Path) -> None:
    body = "Balance was judged against the conventional 0.10 threshold, and the largest difference after matching was 0.031."
    _tex, record, recorder = _run(tmp_path, body, {"results.all_models.Logit.auc": ".71"})
    assert [numbers_sent for _s, numbers_sent in recorder.sent] == [["0.031"]]
    assert [item["number"] for item in record["kept_rule_numbers"]] == ["0.10"]


def test_the_verdict_reads_a_percent_as_its_fraction_and_needs_a_named_rule_key() -> None:
    entries = {"results.engine.population.propensity_bound": {"rendered": "0.95", "value": 0.95, "kind": "general", "label": ""}}
    sentence = "Students whose propensity exceeds 95 percent are set aside."
    start = sentence.index("95")
    end = start + 2
    named = named_rule_keys(sentence, start, end, entries)
    assert [item["key"] for item in named] == [BOUND_KEY]
    offer = offered_keys(sentence, start, end, entries)
    assert rule_number_verdict("95", offer, named) == ("unverified", None)
    other = "The engine used no rule; a reader may set aside scores that exceed 0.90."
    o_start = other.index("0.90")
    assert named_rule_keys(other, o_start, o_start + 4, entries) == []


def test_the_engine_records_its_propensity_bounds() -> None:
    import pandas as pd

    from src import analysis_engine as E

    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 3))
    T = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    frame = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "t": T, "y": rng.normal(size=n)})
    fields = {"treatment": "t", "outcome": "y", "covariates": ("a", "b", "c")}
    att = E.population(frame, E.CausalPlan(estimand="ATT", population="analytic", **fields), X, T)
    assert att.detail["propensity_bound"] == E.TRIM_HIGH
    assert "propensity_floor" not in att.detail
    ate = E.population(frame, E.CausalPlan(estimand="ATE", population="analytic", **fields), X, T)
    assert "propensity_bound" not in ate.detail and "propensity_floor" not in ate.detail
    overlap = E.population(frame, E.CausalPlan(estimand="ATE", population="overlap_05_95", **fields), X, T)
    assert overlap.detail["propensity_floor"] == E.TRIM_LOW
    assert overlap.detail["propensity_bound"] == E.TRIM_HIGH
