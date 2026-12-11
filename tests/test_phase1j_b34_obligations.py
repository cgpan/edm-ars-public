"""Batch 34: an obligation that asks for a figure the engine's population supersedes is withheld.

The Critic saw the positivity guard's counts (the training split's) and
wrote the Writer obligations to print them: round 106's WO07 asks for
"n_treated_used 5,622, n_control_used 3,747", and released
p1j_r2_x1mtheff_x4college_r1 prints its WO06's "13,924 ... of whom 3,851
are treated and 7,397". When the analysis engine supplied the estimates,
such an obligation is not addressed to the Writer (nor shown in its review
report) and is kept in obligations.json as "withheld", with its reason; in
every other passage the Writer reads, such a figure is masked.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"

GUARD_ASK = (
    "Report the positivity restriction: 5 treated students discarded outside control support, "
    "n_treated_used 5,622, n_control_used 3,747."
)


def _results(status: str = "ok") -> dict:
    return {
        "analytic_n": 11470,
        "positivity_diagnostics": {"source": "q46_estimand_aware_guard", "n_treated_used": 5622, "n_control_used": 3747},
        "positivity_diagnostics_analyst": {"n_treated_used": 5622, "n_control_used": 3747},
        "engine": {"status": status, "population": {"n": 11469, "n_input": 11473, "n_treated": 6882, "n_control": 4587, "n_dropped": 4}},
    }


def _data_report() -> dict:
    return {
        "n_train": 9374,
        "positivity_guard": {"schema": "causal-positivity-record", "n_rows": 9374, "n_treated_used": 5622, "n_control_used": 3747},
    }


def _review_report() -> dict:
    return {
        "writer_obligations": [
            {"id": "WO01", "instruction": GUARD_ASK, "assert_kind": "tex_contains", "assert_values": ["5,622", "3,747", "5"]},
            {"id": "WO02", "instruction": "Report the estimation sample of 11,469.", "assert_kind": "tex_contains", "assert_values": ["11,469"]},
            {"id": "WO03", "instruction": "Give the training split, 9,374 students.", "assert_kind": "tex_contains", "assert_values": ["9,374"]},
            {"id": "WO04", "instruction": "Do not print 5,622 anywhere.", "assert_kind": "tex_absent", "assert_values": ["5,622"]},
        ],
        "methodology": {"issues": [
            {"target_agent": "Writer", "severity": "major", "description": "The analysed n is wrong.",
             "recommendation": "Use the analysis code's own sample of 11,470 students."},
        ]},
        "revision_instructions": {"Writer": "Print 5,622 treated students in the Methods."},
        "statistics": {"issues": [
            {"target_agent": "Analyst", "description": "C2: use 11{,}470 as the analysed n."},
            {"target_agent": "Analyst", "description": "Report the M1 estimate with its 95% interval."},
        ]},
        "critic_number_check": {"issues": [{"numbers": [
            {"text": "5,622 treated", "value": 5622.0, "value_before": 3747, "value_after": 11469,
             "artifact_path": "positivity_diagnostics.restricted_population.n_treated_used"},
        ]}]},
    }


def test_only_figures_no_other_visible_record_holds_count() -> None:
    from src.obligations import superseded_only_counts

    only = superseded_only_counts(_results(), _data_report())
    assert {5622, 3747, 11470} <= only
    assert 9374 not in only  # also data_report.n_train, which the agents see
    assert 11469 not in only and 4587 not in only
    assert superseded_only_counts(_results("failed"), _data_report()) == set()
    assert superseded_only_counts(None, _data_report()) == set()


def test_an_obligation_that_asks_for_a_superseded_figure_is_withheld_with_its_reason() -> None:
    from src.obligations import WITHHELD, derive_obligations, withhold_superseded

    obligations = derive_obligations(_review_report())
    kept = withhold_superseded(obligations, _results(), _data_report())
    status = {ob.instruction: ob.status for ob in obligations}
    assert status[GUARD_ASK] == WITHHELD
    assert status["Use the analysis code's own sample of 11,470 students."] == WITHHELD
    assert status["Print 5,622 treated students in the Methods."] == WITHHELD
    withheld = [ob for ob in obligations if ob.status == WITHHELD]
    assert withheld[0].detail.startswith("withheld from the Writer: 5,622, 3,747 is held only by records")
    assert [ob.id for ob in kept] == ["WO02", "WO03", "WO04"]  # the engine's n, a shared figure, a tex_absent
    # Without the engine nothing is withheld and no status changes.
    again = derive_obligations(_review_report())
    assert withhold_superseded(again, _results("failed"), _data_report()) == again
    assert {ob.status for ob in again} == {"open"}


def _no_superseded_figure(text: str) -> bool:
    return not any(form in text for form in ("5,622", "5622", "3,747", "11,470", "11{,}470"))


def test_the_writer_is_neither_told_nor_shown_a_withheld_obligation() -> None:
    from src.agents.writer import Writer
    from src.obligations import MASK, WITHHELD_VIEW_TEXT, review_report_view

    writer = object.__new__(Writer)
    block = writer._obligation_block(_review_report(), _results(), _data_report())
    assert GUARD_ASK not in block and "Print 5," not in block
    assert _no_superseded_figure(block)
    assert "11,469" in block and "9,374" in block
    # A kept obligation keeps its words; its superseded figure is masked.
    assert "Do not print " + MASK + " anywhere." in block
    assert "The paper must NOT contain: " + MASK in block
    report = _review_report()
    before = copy.deepcopy(report)
    view = review_report_view(report, _results(), _data_report())
    assert report == before
    assert _no_superseded_figure(json.dumps(view))
    assert view["writer_obligations"][0] == WITHHELD_VIEW_TEXT
    assert view["methodology"]["issues"][0] == WITHHELD_VIEW_TEXT
    assert view["revision_instructions"]["Writer"] == WITHHELD_VIEW_TEXT
    assert view["writer_obligations"][1] == report["writer_obligations"][1]
    # The two channels say the same of the kept obligation.
    assert view["writer_obligations"][3]["instruction"] == "Do not print " + MASK + " anywhere."
    # A passage addressed to no obligation keeps its words, with the figure masked.
    assert view["statistics"]["issues"][0]["description"] == "C2: use " + MASK + " as the analysed n."
    assert view["statistics"]["issues"][1] == report["statistics"]["issues"][1]
    # A figure stored as a JSON number is masked like one in a sentence; the engine's stays.
    number = view["critic_number_check"]["issues"][0]["numbers"][0]
    assert number["value"] == MASK and number["value_before"] == MASK and number["value_after"] == 11469
    assert number["text"] == MASK + " treated"
    # Without the engine the report is shown as it is.
    assert review_report_view(report, _results("failed"), _data_report()) is report
    # The block without the run's records (the old call) is unchanged.
    assert "5,622" in writer._obligation_block(_review_report())


def test_the_mask_takes_numbers_of_their_own_only() -> None:
    from src.obligations import MASK, mask_superseded, typed_numbers

    only = {14, 62, 5622}
    for text in ("WO14", "C14", "an_14", "X1SES14", "62% of treated", "0.62", "14.5 points", "5,622.4"):
        assert mask_superseded(text, only) == text, text
    assert mask_superseded("14 students; 5,622 and 5{,}622 treated", only) == (
        MASK + " students; " + MASK + " and " + MASK + " treated"
    )
    assert typed_numbers(r"In 2,169 cases \cite{b62x} and \val{results.n_62} of 14 sites") == {2169, 14}
    # biblatex's citation commands, as the recorded papers use them, and LaTeX's thin space.
    assert typed_numbers(r"\parencite{lee-2014} and \textcite[p.~12]{2169} in 5\,622 cases") == {5622}


def test_the_record_keeps_the_withheld_obligation_and_evaluates_the_rest() -> None:
    from src.obligations import record_obligations

    paper = r"The estimation sample holds 11,469 students; the training split 9,374."
    summary = record_obligations(_review_report(), _results(), _data_report(), paper)
    assert summary["n_obligations"] == 6
    assert summary["by_status"] == {"withheld": 3, "closed": 3}
    withheld = [ob for ob in summary["obligations"] if ob["status"] == "withheld"]
    assert all(ob["detail"].endswith("; typed in the manuscript all the same: none") for ob in withheld)
    assert summary["superseded_key_citations"] == 0
    # The monitor says when the paper types a withheld value all the same, and
    # counts the \val citations of a superseded key; a number inside a
    # citation key or a \val argument is not a typed number.
    leaked = record_obligations(
        _review_report(), _results(), _data_report(),
        paper + r" Of them 5,622 were treated \citep{a3747b}; \val{results.positivity_diagnostics.n_control_used}"
        r" controls and \val{data_report.positivity_guard.n_rows_restricted} rows; \val{results.engine.population.n}.",
    )
    first = [ob for ob in leaked["obligations"] if ob["id"] == "WO01"][0]
    assert first["detail"].endswith("; typed in the manuscript all the same: 5,622")
    assert leaked["superseded_key_citations"] == 2
    # No manuscript: the addressed ones are unknown, the withheld ones stay withheld.
    unknown = record_obligations(_review_report(), _results(), _data_report(), None)
    assert unknown["by_status"] == {"withheld": 3, "unknown": 3}
    assert record_obligations({}, _results(), _data_report(), paper) == {}
    # The orchestrator writes this record.
    assert "record_obligations(" in (ROOT / "src/orchestrator.py").read_text(encoding="utf-8")


#: The six obligations the rule withholds in the recorded engine runs (the
#: design review named the same six).
RECORDED_WITHHELD = {
    "p1j_r105_ho_cau_apmath_college_r1": ["WO06"],
    "p1j_r106_x1mtheff_x4college_r1": ["WO07"],
    "p1j_r1_ho_cau_apmath_college_r1": ["WO01"],
    "p1j_r2_x1mtheff_x4college_r1": ["WO06", "WO12"],
    "p1j_r91_ho_cau_apmath_college_r1": ["WO05"],
}


@pytest.mark.skipif(
    not all((OUTPUT / cell / "review_report.json").is_file() for cell in RECORDED_WITHHELD),
    reason="the recorded engine runs are not present",
)
def test_the_recorded_engine_runs_withhold_the_six_obligations() -> None:
    from src.obligations import WITHHELD, derive_obligations, withhold_superseded

    found = {}
    for engine in sorted(OUTPUT.glob("*/engine_results.json")):
        if "heldout" in str(engine) or "ho3" in str(engine):
            continue
        run = engine.parent
        review = run / "review_report.json"
        if not review.is_file():
            continue
        obligations = derive_obligations(json.loads(review.read_text(encoding="utf-8")))
        withhold_superseded(
            obligations,
            json.loads((run / "results.json").read_text(encoding="utf-8")),
            json.loads((run / "data_report.json").read_text(encoding="utf-8")),
        )
        ids = [ob.id for ob in obligations if ob.status == WITHHELD]
        if ids:
            found[run.name] = ids
    assert found == RECORDED_WITHHELD
