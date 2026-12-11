"""Batch 33: the host's words for a median split in the spec the agents read.

The host holds the files of a declared median split to "at or above the
median is 1" (batch 30). Round 106's spec said "above-median ... versus
at-or-below-median" in its research question, and the paper printed it
beside "at or above ... strictly below". After every ProblemFormulator
output, and again in the orchestrator's carry of a locked spec, the host
replaces a contrary wording in ``research_question``, ``treatment_contrast``
and every string under ``treatment`` from a closed list; detection and
replacement are one list. Other fields are recorded, not changed. Each
application that finds something adds an entry to the record.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


def _spec(**fields):
    spec = {
        "task_type": "causal_soo",
        "treatment": {"variable": "X1MTHEFF", "operationalization": "median_split_binary"},
        "research_question": "What is the ATT of above-median versus below-median self-efficacy?",
        "treatment_contrast": "Treated = students at or above the median; control = students strictly below it.",
    }
    spec.update(fields)
    return spec


def _record(path: Path) -> dict:
    return json.loads((path / "tie_word_reconciliation.json").read_text(encoding="utf-8"))


def test_round_106_the_question_loses_its_contrary_phrase_and_nothing_else_changes() -> None:
    from src.tie_words import contrary_phrases, reconcile_tie_words

    spec = _spec(research_question=(
        "In the HSLS:09 analytic sample, what is the estimated ATT of having above-median self-efficacy "
        "(X1MTHEFF, binary split at the analytic-sample median) versus at-or-below-median self-efficacy?"
    ))
    repaired, record = reconcile_tie_words(None, spec)
    assert "versus below-median self-efficacy" in repaired["research_question"]
    assert contrary_phrases(repaired["research_question"], "X1MTHEFF") == []
    assert repaired["treatment_contrast"] == spec["treatment_contrast"]
    assert repaired["treatment"] == spec["treatment"]
    assert [change["field"] for change in record["changes"]] == ["research_question"]
    assert record["changes"][0]["before"] == spec["research_question"]  # the ProblemFormulator's text is kept
    assert spec["research_question"].endswith("at-or-below-median self-efficacy?")  # the input is not changed


def test_round_2_a_contrast_that_declares_the_contrary_rule_is_given_the_hosts() -> None:
    from src.tie_words import contrary_phrases, reconcile_tie_words

    spec = _spec(treatment_contrast=(
        "Treated = students with X1MTHEFF strictly above the analytic-sample median; "
        "control = students at or below the median."
    ))
    repaired, record = reconcile_tie_words(None, spec)
    assert repaired["treatment_contrast"] == (
        "Treated = students with X1MTHEFF at or above the analytic-sample median; control = students below the median."
    )
    assert contrary_phrases(repaired["treatment_contrast"], "X1MTHEFF") == []
    assert record["changes"][0]["how"] == "replaced from the closed list"


def test_a_spec_that_states_the_tie_rule_elsewhere_keeps_those_fields_and_says_so() -> None:
    from src.tie_words import reconcile_tie_words

    limitation = "Students at exactly the median are assigned to control by the at-or-below rule."
    spec = _spec(
        treatment_contrast="Treated = strictly above the median; control = at or below the median.",
        potential_limitations=["A limitation.", limitation],
    )
    repaired, record = reconcile_tie_words(None, spec)
    assert repaired["potential_limitations"] == spec["potential_limitations"]
    assert record["contrary_elsewhere_not_changed"] == [{"field": "potential_limitations[1]", "phrase": "at-or-below"}]


def test_every_string_under_treatment_is_repaired_and_a_loose_label_is_left_alone() -> None:
    from src.tie_words import reconcile_tie_words

    nested = _spec()
    nested["treatment"] = dict(
        nested["treatment"],
        operationalization_detail="T = 1 if X1MTHEFF > median, else 0",
        treatment_contrast={
            "treated_definition": "X1MTHEFF >= analytic-sample median",
            "control_definition": "X1MTHEFF < analytic-sample median (at-or-below-median math self-efficacy)",
        },
    )
    repaired, record = reconcile_tie_words(None, nested)
    assert repaired["treatment"]["treatment_contrast"] == {
        "treated_definition": "X1MTHEFF >= analytic-sample median",
        "control_definition": "X1MTHEFF < analytic-sample median (below-median math self-efficacy)",
    }
    assert repaired["treatment"]["operationalization_detail"] == "T = 1 if X1MTHEFF >= median, else 0"
    assert repaired["treatment"]["variable"] == "X1MTHEFF"
    assert [change["field"] for change in record["changes"]] == ["treatment"]
    # Loose labels ("above-median", "below-median") are not contrary: no record, no change.
    loose = _spec()
    assert reconcile_tie_words(None, loose) == (loose, None)


def test_a_symbol_or_word_that_is_not_about_the_split_is_not_touched() -> None:
    from src.tie_words import contrary_phrases, reconcile_tie_words

    spec = _spec(
        research_question=(
            "Among students whose SES > 0, what is the ATT of above-median versus below-median "
            "self-efficacy, with the median taken on the analytic sample?"
        ),
        treatment_contrast=(
            "Treated = at or above the median; control = below it. Effects are reported where "
            "p <= .05 against the median-split null; scores that stayed flat or below the median are kept."
        ),
    )
    repaired, record = reconcile_tie_words(None, spec)
    assert repaired == spec
    assert record["changes"] == [] and record["contrary_elsewhere_not_changed"] == []
    # The broad detector's hits stay visible in the record.
    assert record["broad_detector_after_repair"] == [
        {"field": "research_question", "phrase": ">"},
        {"field": "treatment_contrast", "phrase": "<="},
    ]
    assert contrary_phrases(spec["treatment_contrast"], "X1MTHEFF") == []


def test_a_gap_of_the_list_is_not_repaired_but_is_recorded(tmp_path: Path) -> None:
    from src.tie_words import reconcile_tie_words, write_record

    # A "." between the wording and "median" stops both windows (the second look's examples).
    spec = _spec(treatment_contrast=(
        "Treated = X1MTHEFF > 0.10, the analytic-sample median; control = at or below 0.10 (the median of X1MTHEFF)."
    ))
    repaired, record = reconcile_tie_words(None, spec)
    assert repaired == spec and record["changes"] == []
    assert record["broad_detector_after_repair"] == [
        {"field": "treatment_contrast", "phrase": ">"},
        {"field": "treatment_contrast", "phrase": "at or below"},
    ]
    assert write_record(str(tmp_path), record, "ProblemFormulator, its spec, revision cycle 0")
    assert _record(tmp_path)["applications"][0]["broad_detector_after_repair"] == record["broad_detector_after_repair"]


def test_mixed_separators_and_symbols_after_the_variable_are_caught_and_replaced() -> None:
    from src.tie_words import contrary_phrases, reconcile_tie_words

    spec = _spec(
        research_question="What is the ATT of above-median versus at-or below the median self-efficacy?",
        treatment_contrast=(
            "Treated = x1mtheff > the analytic-sample median; control = X1MTHEFF<= the median; "
            "in words, strictly-above the median versus the rest."
        ),
    )
    repaired, record = reconcile_tie_words(None, spec)
    assert repaired["research_question"] == "What is the ATT of above-median versus below the median self-efficacy?"
    assert repaired["treatment_contrast"] == (
        "Treated = x1mtheff >= the analytic-sample median; control = X1MTHEFF< the median; "
        "in words, at or above the median versus the rest."
    )
    for field in ("research_question", "treatment_contrast"):
        assert contrary_phrases(repaired[field], "X1MTHEFF") == []
    assert [change["how"] for change in record["changes"]] == ["replaced from the closed list"] * 2


def test_a_spec_without_a_median_split_is_not_touched() -> None:
    from src.tie_words import reconcile_tie_words

    spec = _spec(research_question="Students at or below the median income?")
    spec["treatment"] = {"variable": "apmth_credit_any_derived", "operationalization": "X3TCREDAPMTH > 0"}
    assert reconcile_tie_words(None, spec) == (spec, None)
    assert reconcile_tie_words(None, None) == (None, None)


def test_where_one_pass_leaves_a_wording_the_question_goes_back_to_the_locked_one() -> None:
    from src.tie_words import reconcile_tie_words

    # The replacement forms the phrase again: "at or [at or below] below" -> "at or below below".
    locked = {"research_question": "What is the ATT of above-median self-efficacy on college attendance?"}
    spec = _spec(research_question="What is the ATT of above-median versus at or at or below below the median self-efficacy?")
    repaired, record = reconcile_tie_words(locked, spec)
    assert repaired["research_question"] == locked["research_question"]
    assert record["changes"][0]["how"].startswith(
        "returned to the reference question (the locked spec's; on a revision without a locked spec, the previous cycle's)"
    )


def test_without_a_locked_question_the_question_keeps_the_repair_and_never_takes_the_contrast() -> None:
    from src.tie_words import reconcile_tie_words

    spec = _spec(research_question="What is the ATT of above-median versus at or at or below below the median self-efficacy?")
    for locked in (None, {"research_question": ""}, {"research_question": "ATT of at-or-below-median efficacy?"}):
        repaired, record = reconcile_tie_words(locked, spec)
        assert repaired["research_question"] == (
            "What is the ATT of above-median versus at or below below the median self-efficacy?"
        )
        assert "Treated =" not in repaired["research_question"]
        assert record["changes"][0]["how"] == (
            "replaced from the closed list as far as it goes; left, with no reference question to return to: at or below"
        )


def test_where_one_pass_leaves_a_wording_the_contrast_is_the_hosts_and_keeps_its_type() -> None:
    from src.tie_words import host_contrast, reconcile_tie_words

    as_text = _spec(treatment_contrast="Treated = at or above the median; control = at or at or below below the median.")
    repaired, record = reconcile_tie_words(None, as_text)
    assert repaired["treatment_contrast"] == host_contrast(as_text)
    assert repaired["treatment_contrast"].startswith("Treated = students whose X1MTHEFF is at or above the median")
    assert record["changes"][0]["how"].endswith("written from the host's rule")
    as_dict = _spec(treatment_contrast={
        "treated_definition": "at or above the median",
        "control_definition": "at or at or below below the median",
    })
    repaired, _record_ = reconcile_tie_words(None, as_dict)
    assert repaired["treatment_contrast"] == {
        "treated_definition": "at or above the median",
        "control_definition": host_contrast(as_dict),
    }


def test_the_record_adds_each_application_and_keeps_the_first(tmp_path: Path) -> None:
    from src.tie_words import reconcile_tie_words, write_record

    spec = _spec(
        research_question="ATT of above-median versus at-or-below-median self-efficacy?",
        methodological_concerns=["Ties at the median go to control (at or below the median)."],
    )
    repaired, first = reconcile_tie_words(None, spec)
    assert write_record(str(tmp_path), first, "ProblemFormulator, its spec")
    # The orchestrator's later call on the same spec changes nothing but finds the other field again.
    again, second = reconcile_tie_words(None, repaired)
    assert again == repaired and second["changes"] == []
    write_record(str(tmp_path), second, "orchestrator, after the carry of the locked spec, revision cycle 0")
    # A call that finds nothing adds nothing.
    assert write_record(str(tmp_path), reconcile_tie_words(None, _spec())[1], "nowhere") is None
    document = _record(tmp_path)
    assert document["schema"] == "tie-word-reconciliation/1"
    assert [entry["where"] for entry in document["applications"]] == [
        "ProblemFormulator, its spec",
        "orchestrator, after the carry of the locked spec, revision cycle 0",
    ]
    assert document["applications"][0]["changes"][0]["before"] == spec["research_question"]
    assert document["applications"][1]["contrary_elsewhere_not_changed"] == [
        {"field": "methodological_concerns[0]", "phrase": "at or below"}
    ]


def test_an_earlier_file_of_another_shape_is_kept_as_text(tmp_path: Path) -> None:
    from src.tie_words import RECORD_FILE, reconcile_tie_words, write_record

    (tmp_path / RECORD_FILE).write_text("not a record", encoding="utf-8")
    _repaired, record = reconcile_tie_words(None, _spec(research_question="ATT of above versus at or below the median?"))
    write_record(str(tmp_path), record, "ProblemFormulator, its spec")
    document = _record(tmp_path)
    assert document["earlier_file_not_read"] == "not a record"
    assert len(document["applications"]) == 1


def test_the_problem_formulator_applies_it_and_writes_the_record(tmp_path: Path) -> None:
    from src.agents.problem_formulator import ProblemFormulator

    pf = object.__new__(ProblemFormulator)
    pf.ctx = SimpleNamespace(output_dir=str(tmp_path), log=[], errors=[])
    pf.agent_name = "ProblemFormulator"
    spec = _spec(research_question="ATT of above-median versus at-or-below-median self-efficacy?")
    repaired = pf._host_tie_words(spec, None, "ProblemFormulator, its spec")
    assert repaired["research_question"] == "ATT of above-median versus below-median self-efficacy?"
    assert _record(tmp_path)["applications"][0]["where"] == "ProblemFormulator, its spec, revision cycle 0"
    assert "Median split worded in the host's terms in research_question" in pf.ctx.log[-1]["message"]
    assert "(ProblemFormulator, its spec, revision cycle 0; record: " in pf.ctx.log[-1]["message"]
    # A spec with nothing to repair is returned as it is, and no record is written.
    other = tmp_path / "other"
    other.mkdir()
    pf.ctx.output_dir = str(other)
    plain = _spec()
    assert pf._host_tie_words(plain, None, "ProblemFormulator, its spec") is plain
    assert not (other / "tie_word_reconciliation.json").exists()
    # An earlier record that is not UTF-8 stops neither the repair nor the stage, and is not touched.
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "tie_word_reconciliation.json").write_bytes(b"\xff\xfe\x00not utf-8")
    pf.ctx.output_dir = str(broken)
    pf.ctx.revision_cycle = 1
    assert pf._host_tie_words(spec, None, "ProblemFormulator, its spec")["research_question"] == repaired["research_question"]
    assert pf.ctx.errors[-1].startswith("Tie-word record not written: ")
    assert (broken / "tie_word_reconciliation.json").read_bytes() == b"\xff\xfe\x00not utf-8"
    assert "(ProblemFormulator, its spec, revision cycle 1)" in pf.ctx.log[-1]["message"]


def test_the_orchestrator_repairs_a_locked_runs_spec_and_adds_its_own_entry(tmp_path: Path) -> None:
    from src.agents.problem_formulator import ProblemFormulator
    from src.orchestrator import Orchestrator

    messages: list[str] = []
    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(locked_research_spec={"research_question": "ATT?"}, output_dir=str(tmp_path), log=[], revision_cycle=2)
    orch._log = lambda _agent, message: messages.append(message)  # type: ignore[method-assign]
    # A spec the ProblemFormulator did not repair: the orchestrator changes it in place.
    spec = _spec(treatment_contrast="Treated = strictly above the median; control = the rest.")
    out = orch._carry_locked_guidance(spec)
    assert out["treatment_contrast"] == "Treated = at or above the median; control = the rest."
    assert _record(tmp_path)["applications"][0]["where"] == "orchestrator, after the carry of the locked spec, revision cycle 2"
    assert any(message.startswith("Median split worded in the host's terms in treatment_contrast") for message in messages)
    # After the ProblemFormulator's own call, the orchestrator's call keeps that entry and adds its own.
    second = tmp_path / "second"
    second.mkdir()
    orch.ctx.output_dir = str(second)
    pf = object.__new__(ProblemFormulator)
    pf.ctx = SimpleNamespace(output_dir=str(second), log=[], errors=[], revision_cycle=2)
    pf.agent_name = "ProblemFormulator"
    written = _spec(
        research_question="ATT of above-median versus at-or-below-median self-efficacy?",
        potential_limitations=["Ties at the median go to control (at-or-below-median)."],
    )
    repaired = pf._host_tie_words(written, None, "ProblemFormulator, its spec")
    orch._carry_locked_guidance(repaired)
    applications = _record(second)["applications"]
    assert [entry["where"] for entry in applications] == [
        "ProblemFormulator, its spec, revision cycle 2",
        "orchestrator, after the carry of the locked spec, revision cycle 2",
    ]
    assert applications[0]["changes"][0]["before"] == written["research_question"]
    assert applications[1]["changes"] == []
    # An earlier record that is not UTF-8 does not stop the carry, and is not touched.
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "tie_word_reconciliation.json").write_bytes(b"\xff\xfe\x00not utf-8")
    orch.ctx.output_dir = str(broken)
    again = _spec(treatment_contrast="Treated = strictly above the median; control = the rest.")
    assert orch._carry_locked_guidance(again)["treatment_contrast"] == "Treated = at or above the median; control = the rest."
    assert any(message.startswith("Tie-word record not written: ") for message in messages)
    assert (broken / "tie_word_reconciliation.json").read_bytes() == b"\xff\xfe\x00not utf-8"
    # Without a locked spec the orchestrator's carry returns before the repair.
    orch.ctx.locked_research_spec = None
    unlocked = _spec(treatment_contrast="Treated = strictly above the median; control = the rest.")
    assert orch._carry_locked_guidance(unlocked)["treatment_contrast"] == "Treated = strictly above the median; control = the rest."
