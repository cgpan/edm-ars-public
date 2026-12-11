"""Batch 27: a run ends with one page a person can read (run_outcome.md).

A released run left paper.pdf and a blocked one unresolved_issues.md; a run
that stopped before a paper was written left only JSON and a log. The page is
written from the run's own records when the pipeline returns, when it raises
and when a start is refused for missing raw data. It calls no model and never
changes a run's result. Every folder here is temporary; no test reads or
writes a recorded output folder.

The first review of this batch found the page saying the opposite of the
record on recorded runs ("the question has a draft answer" above "the primary
analysis produced no estimate"; "a paper was released" against an aborted
run). Each of those endings has a test below.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import main as main_module
from src import run_outcome
from src.context import PipelineState
from src.run_outcome import (
    OUTCOME_FILE,
    RECORDS_DISAGREE,
    REFUSED,
    RELEASED,
    STOPPED,
    WRITTEN_NOT_RELEASED,
    build_run_outcome,
    classify_outcome,
    primary_analysis_failed,
    release_decided,
    state_text,
    write_run_outcome,
)

ROOT = Path(__file__).parent.parent
SPEC = {
    "task_type": "psychometrics",
    "dataset": "els_2002",
    "research_question": "Do the five mathematics self-efficacy items form one scale for tenth graders?",
}


def _status(folder: Path, payload: Any) -> None:
    (folder / "run_status.json").write_text(json.dumps(payload), encoding="utf-8")


def _signals(*items: tuple[str, str, bool]) -> dict[str, Any]:
    return {
        "signals": [
            {"code": code, "text": text, "blocking": blocking, "count": 1}
            for code, text, blocking in items
        ]
    }


def _pdf(folder: Path, name: str = "paper.pdf") -> None:
    (folder / name).write_bytes(b"%PDF-1.5")


class TestAReleasedPaper:
    def test_the_page(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        _status(
            tmp_path,
            {
                "released": True,
                "reason": "",
                "release": _signals(("key_role_mismatch", "2 occurrences: a sentence binds a threshold to the wrong kind of key", False)),
                "errors": ["arxiv returned 429", "retry succeeded"],
            },
        )
        page = build_run_outcome(
            str(tmp_path), research_spec=SPEC, completed_stages=["WRITING", "VERIFYING"], final_state=PipelineState.COMPLETED
        )
        assert "## A paper was released." in page
        assert "The paper is `paper.pdf` in this folder." in page
        assert "- **The question:** " + SPEC["research_question"] in page
        assert "els_2002" in page and "a measurement study of a scale" in page
        assert "None of them blocks a release" in page
        assert "a sentence binds a threshold to the wrong kind of key (`key_role_mismatch`)" in page
        assert "What blocks it" not in page and "What stopped it" not in page
        assert "- `paper.pdf`: the paper" in page
        # A released run's recovered errors are shown too.
        assert "- arxiv returned 429" in page
        assert "- Final state: COMPLETED" in page

    def test_released_in_the_status_and_an_aborted_run_is_not_called_released(self, tmp_path: Path) -> None:
        """A folder started again keeps the earlier run's status; the page must not repeat it."""
        _pdf(tmp_path)
        _status(tmp_path, {"released": True, "reason": ""})
        status = json.loads((tmp_path / "run_status.json").read_text())
        assert classify_outcome(str(tmp_path), status, ["FORMULATING"], PipelineState.ABORTED) == RECORDS_DISAGREE
        assert classify_outcome(str(tmp_path), status, ["FORMULATING"], "INCOMPLETE") == RECORDS_DISAGREE
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING"], final_state=PipelineState.ABORTED)
        assert "A paper was released." not in page
        assert "## The run's records disagree about whether a paper was released." in page
        assert "finished in the state ABORTED" in page
        assert "treat this folder as holding no released paper" in page

    def test_released_in_the_status_and_no_pdf_is_not_called_released(self, tmp_path: Path) -> None:
        _status(tmp_path, {"released": True, "reason": ""})
        page = build_run_outcome(str(tmp_path), final_state="COMPLETED")
        assert classify_outcome(str(tmp_path), {"released": True}, None, "COMPLETED") == RECORDS_DISAGREE
        assert "A paper was released." not in page
        assert "There is no `paper.pdf` in this folder." in page
        assert "The paper is `paper.pdf`" not in page

    def test_with_its_pdf_the_status_is_believed_for_a_completed_or_unknown_state_only(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        assert classify_outcome(str(tmp_path), {"released": True}) == RELEASED
        assert classify_outcome(str(tmp_path), {"released": True}, None, PipelineState.COMPLETED) == RELEASED
        # A folder started again and stopped in mid-run keeps the earlier run's status and PDF.
        assert classify_outcome(str(tmp_path), {"released": True}, ["FORMULATING"], "ANALYZING") == RECORDS_DISAGREE
        assert classify_outcome(str(tmp_path), {"released": True}, ["FORMULATING"], PipelineState.VERIFYING) == RECORDS_DISAGREE
        _status(tmp_path, {"released": True, "reason": ""})
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING"], final_state="ANALYZING")
        assert "## The run's records disagree about whether a paper was released." in page
        assert "finished in the state ANALYZING" in page and "A paper was released." not in page


class TestAPaperWrittenAndNotReleased:
    def test_blocked_by_a_check(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        _pdf(tmp_path, "paper_draft_unresolved.pdf")
        (tmp_path / "unresolved_issues.md").write_text("# Unresolved issues\n", encoding="utf-8")
        _status(
            tmp_path,
            {
                "released": False,
                "reason": "1 table runs off the page",
                "release": _signals(
                    ("table_overflow", "1 table runs off the page", True),
                    ("critic_not_pass", "critic verdict was not PASS", False),
                ),
            },
        )
        page = build_run_outcome(str(tmp_path), research_spec=SPEC, completed_stages=["WRITING", "VERIFYING"], final_state="INCOMPLETE")
        assert "## A paper was written and is not released." in page
        assert "The question has a draft answer" in page
        assert "The draft is `paper_draft_unresolved.pdf` in this folder." in page
        blocked = page.split("**What blocks it:**", 1)[1].split("## How far it got", 1)[0]
        assert "1 table runs off the page (`table_overflow`)" in blocked
        assert "critic verdict was not PASS" not in blocked
        assert "- `unresolved_issues.md`: the open issues of the draft" in page
        assert "- `paper.pdf`: the draft, as compiled" in page

    @pytest.mark.parametrize(
        "status",
        [
            {
                "released": False,
                "reason": "the primary analysis produced no estimate, so there is nothing to report",
                "analysis": {"primary_analysis_failed": True, "stage_reached": "WRITING"},
                "release": {"signals": []},
            },
            {
                "released": False,
                "reason": "blocked",
                "release": _signals(("primary_analysis_failed", "the primary analysis produced no estimate, so there is nothing to report", True)),
            },
        ],
    )
    def test_a_failed_main_analysis_is_never_called_a_draft_answer(self, tmp_path: Path, status: dict) -> None:
        """Six of the 29 recorded blocked runs: the page said the opposite of the record."""
        _pdf(tmp_path)
        _status(tmp_path, status)
        assert primary_analysis_failed(status)
        page = build_run_outcome(str(tmp_path), research_spec=SPEC, completed_stages=["WRITING", "VERIFYING"])
        assert "## A paper was written and is not released." in page
        assert "draft answer" not in page
        assert "The run could not answer its question: its main analysis produced no estimate." in page
        assert "It does not report the result the question asks for." in page

    def test_a_non_blocking_signal_of_that_name_does_not_count(self) -> None:
        status = {"release": _signals(("primary_analysis_failed", "recorded and repaired", False))}
        assert not primary_analysis_failed(status)
        assert not primary_analysis_failed({"analysis": "odd"})
        assert not primary_analysis_failed(None)

    def test_a_guard_stop_after_writing_is_not_said_to_have_failed_its_checks(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        _status(
            tmp_path,
            {
                "released": False,
                "reason": "run_guard: stopped on the call limit 400 calls",
                "status_written_by": "run_guard",
                "release": _signals(("run_guard_calls", "run_guard: stopped on the call limit 400 calls after 400 calls at stage VERIFYING", True)),
            },
        )
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING", "WRITING"], final_state="VERIFYING")
        assert "did not pass the checks" not in page
        assert "The run ended before it finished checking its paper" in page
        assert "an unchecked draft" in page
        assert not release_decided(json.loads((tmp_path / "run_status.json").read_text()))
        assert "**What stopped it:**" in page and "**What blocks it:**" not in page
        assert "stopped on the call limit 400 calls" in page

    def test_a_draft_whose_checking_crashed_is_not_said_to_have_failed_its_checks(self, tmp_path: Path) -> None:
        """What the pipeline leaves when it raises inside VERIFYING after the paper was written."""
        _pdf(tmp_path)
        status = {
            "released": False,
            "reason": "KeyError: 'pdf_sha256'",
            "status_written_by": "terminal_writer",
            "terminal_state": "ABORTED",
            "errors": ["pipeline raised: KeyError: 'pdf_sha256'"],
            "analysis": {"stage_reached": "WRITING"},
            "release": {"signals": []},
        }
        _status(tmp_path, status)
        assert not release_decided(status)
        page = build_run_outcome(
            str(tmp_path), completed_stages=["FORMULATING", "WRITING"], final_state=PipelineState.ABORTED
        )
        assert "## A paper was written and is not released." in page
        assert "did not pass the checks" not in page and "draft answer" not in page
        assert "The run ended before it finished checking its paper, so no release decision was made." in page
        assert "**What stopped it:**" in page and "**What blocks it:**" not in page
        assert "- KeyError: 'pdf_sha256'" in page

    def test_a_draft_with_no_status_at_all_is_an_unchecked_draft(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING", "WRITING"], final_state="VERIFYING")
        assert "did not pass the checks" not in page
        assert "an unchecked draft" in page
        assert "- the run recorded no reason" in page

    def test_the_designed_raise_leaves_the_release_decisions_own_status(self, tmp_path: Path) -> None:
        """A release-invariant violation: the decision said released, a fail-closed fact was observed.

        VERIFYING writes its own status for it (no blocking signal, the
        violation as the reason, the violations under release) and then raises.
        """
        _pdf(tmp_path)
        status = {
            "released": False,
            "reason": "release invariant violated: table_overflow=1",
            "release": {
                **_signals(("critic_not_pass", "critic verdict was not PASS", False)),
                "status": "blocked",
                "released": False,
                "invariant_violations": {"table_overflow": 1},
            },
            "release_invariant": {"checked": True, "violations": {"table_overflow": 1}},
            "errors": ["release invariant violated: table_overflow=1"],
        }
        _status(tmp_path, status)
        assert release_decided(status)
        page = build_run_outcome(
            str(tmp_path),
            completed_stages=["FORMULATING", "WRITING"],
            final_state=PipelineState.ABORTED,
            errors=["release invariant violated: table_overflow=1", "pipeline raised: ReleaseInvariantError: release invariant violated: table_overflow=1"],
        )
        assert "## A paper was written and is not released." in page
        assert "the draft did not pass the checks a paper must pass to be released" in page
        blocked = page.split("**What blocks it:**", 1)[1].split("**Errors the run recorded**", 1)[0]
        assert "- release invariant violated: table_overflow=1" in blocked
        assert "critic verdict was not PASS" not in blocked

    def test_a_draft_with_no_pdf_names_its_source_and_claims_no_pdf(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
        _status(tmp_path, {"released": False, "reason": "40 LaTeX errors after repair"})
        page = build_run_outcome(str(tmp_path), completed_stages=["WRITING"], final_state="INCOMPLETE")
        assert "## A paper was written and is not released." in page
        assert "No PDF was produced; `paper.tex` in this folder is the draft's source." in page
        assert "The PDF in this folder" not in page and "`paper.pdf`" not in page
        assert "- `paper.tex`: the source of whatever was written" in page


class TestARunThatStoppedBeforeAPaper:
    def test_the_page(self, tmp_path: Path) -> None:
        _status(
            tmp_path,
            {
                "released": False,
                "reason": "ENGINEERING failed: the analytic sample has 412 rows, below the floor of 1000",
                "status_written_by": "terminal_writer",
                "terminal_state": "ABORTED",
                "errors": ["arxiv 429 (1)", "arxiv 429 (2)", "arxiv 429 (3)", "arxiv 429 (3)", "analytic n 412 < 1000", "retry 1 failed", "retry 2 failed"],
                "analysis": {"stage_reached": "pre-WRITING"},
                "release": {"signals": []},
            },
        )
        (tmp_path / "unresolved_issues.md").write_text("# Unresolved issues\n", encoding="utf-8")
        page = build_run_outcome(
            str(tmp_path), research_spec=SPEC, completed_stages=[PipelineState.FORMULATING], final_state=PipelineState.ABORTED
        )
        assert "## The run stopped before a paper was written." in page
        assert "The question was not answered." in page
        assert "No paper and no draft came out of this run." in page
        assert "**What stopped it:** ENGINEERING failed: the analytic sample has 412 rows" in page
        assert "The run ended in the state ABORTED." in page
        # The cause is among the last errors: the last five of the six distinct ones.
        assert "(the last 5 of 6)" in page
        assert "- arxiv 429 (1)" not in page
        assert "- analytic n 412 < 1000" in page and "- retry 2 failed" in page
        assert page.count("- arxiv 429 (3)") == 1
        assert "- Stages completed: FORMULATING" in page and "- Final state: ABORTED" in page
        assert "PipelineState" not in page
        assert "- `unresolved_issues.md`: what the run recorded as unresolved" in page

    def test_an_empty_folder_says_what_is_missing(self, tmp_path: Path) -> None:
        page = build_run_outcome(str(tmp_path))
        assert classify_outcome(str(tmp_path), None) == STOPPED
        assert "none was recorded" in page
        assert "the run recorded no reason" in page
        assert "- Stages completed: none recorded" in page
        assert "- none of the files this page describes is in the folder" in page

    def test_a_reason_given_by_the_entry_point_is_used_when_the_run_recorded_none(self, tmp_path: Path) -> None:
        page = build_run_outcome(str(tmp_path), stop_reason="the run ended in an error before it recorded a result")
        assert "**What stopped it:** the run ended in an error before it recorded a result" in page

    def test_this_runs_own_stages_decide_not_an_earlier_runs_files(self, tmp_path: Path) -> None:
        """A finished folder started again and stopped before writing: the PDF there is not this run's."""
        _pdf(tmp_path)
        guard = {
            "released": False,
            "reason": "run_guard: stopped on the spend limit at stage ANALYZING",
            "status_written_by": "run_guard",
            "analysis": {"stage_reached": "WRITING"},
        }
        for status in (None, guard, {"released": False, "reason": "x"}):
            assert classify_outcome(str(tmp_path), status, ["FORMULATING", "ENGINEERING"], "ANALYZING") == STOPPED
        _status(tmp_path, guard)
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING", "ENGINEERING"], final_state="ANALYZING")
        assert "## The run stopped before a paper was written." in page
        assert "this run did not finish its writing stage" in page
        assert "is this run's unfinished draft, or it was left by an earlier run in the same folder" in page
        assert "is not this run's" not in page
        assert "unchecked draft" not in page and "The draft is" not in page
        assert "- `paper.pdf`: a PDF this run did not finish; its own unfinished draft or an earlier run's" in page

    def test_a_stop_inside_the_writing_stage_does_not_disown_the_runs_own_draft(self, tmp_path: Path) -> None:
        """The Writer puts paper.tex on disk before the stage is marked complete; a guard stop can fall there."""
        (tmp_path / "paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
        _status(
            tmp_path,
            {
                "released": False,
                "reason": "run_guard: stopped on the call limit 400 calls after 400 calls at stage WRITING (before writer's call)",
                "status_written_by": "run_guard",
                "release": _signals(("run_guard_calls", "run_guard: stopped on the call limit 400 calls after 400 calls at stage WRITING (before writer's call)", True)),
            },
        )
        page = build_run_outcome(
            str(tmp_path), completed_stages=["FORMULATING", "ENGINEERING", "ANALYZING"], final_state="WRITING"
        )
        assert "## The run stopped before a paper was written." in page
        assert "at stage WRITING" in page
        assert "is not this run's" not in page and "an earlier run's records" not in page
        assert "The file is this run's unfinished draft, or it was left by an earlier run in the same folder." in page

    def test_a_folder_read_afterwards_goes_by_its_status_then_by_its_files(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        assert classify_outcome(str(tmp_path), None) == WRITTEN_NOT_RELEASED
        assert classify_outcome(str(tmp_path), {"released": False, "analysis": {"stage_reached": "WRITING"}}) == WRITTEN_NOT_RELEASED
        assert classify_outcome(str(tmp_path), {"released": False, "analysis": {"stage_reached": "pre-WRITING"}}) == STOPPED

    def test_a_template_tex_is_not_a_written_paper(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
        status = {"released": False, "reason": "blocked"}
        assert classify_outcome(str(tmp_path), status, ["FORMULATING", "ENGINEERING"]) == STOPPED
        assert classify_outcome(str(tmp_path), status, ["FORMULATING", "WRITING"]) == WRITTEN_NOT_RELEASED
        page = build_run_outcome(str(tmp_path), completed_stages=["FORMULATING"])
        assert "A paper file is in this folder, but this run did not finish its writing stage." in page
        assert "No paper and no draft came out of this run." not in page

    def test_a_raise_before_writing_as_the_pipeline_records_it(self, tmp_path: Path) -> None:
        _status(
            tmp_path,
            {
                "released": False,
                "reason": "ValueError: the extract has no outcome column",
                "status_written_by": "terminal_writer",
                "terminal_state": "ABORTED",
                "errors": ["pipeline raised: ValueError: the extract has no outcome column"],
                "analysis": {"stage_reached": "pre-WRITING"},
                "release": {"signals": []},
            },
        )
        page = build_run_outcome(
            str(tmp_path),
            completed_stages=[PipelineState.FORMULATING],
            final_state=PipelineState.ABORTED,
            errors=["pipeline raised: ValueError: the extract has no outcome column"],
            stop_reason="the run ended in an error before it recorded a result",
        )
        assert "## The run stopped before a paper was written." in page
        assert "**What stopped it:** ValueError: the extract has no outcome column" in page
        assert "before it recorded a result" not in page
        assert page.count("pipeline raised: ValueError: the extract has no outcome column") == 1
        assert "- Final state: ABORTED" in page

    def test_a_stale_pre_writing_status_does_not_hide_a_paper_the_run_wrote(self, tmp_path: Path) -> None:
        """An earlier attempt's status is merged into; the run's own stages are fresher."""
        _pdf(tmp_path)
        status = {"released": False, "reason": "guard stop", "analysis": {"stage_reached": "pre-WRITING"}}
        assert classify_outcome(str(tmp_path), status, ["FORMULATING", "WRITING"]) == WRITTEN_NOT_RELEASED
        assert classify_outcome(str(tmp_path), status, ["FORMULATING"]) == STOPPED


class TestAStartThatWasRefused:
    REFUSAL = "Raw data not found: /x/data/raw/els.csv Dataset 'els_2002' cannot run without its CSV. No API call has been made."

    def test_the_page_says_nothing_ran(self, tmp_path: Path) -> None:
        page = build_run_outcome(str(tmp_path), refused=self.REFUSAL, completed_stages=[], final_state="INITIALIZED")
        assert classify_outcome(str(tmp_path), None, [], "INITIALIZED", refused=True) == REFUSED
        assert "## This start was refused; nothing ran." in page
        assert self.REFUSAL in page
        assert "What blocks it" not in page and "draft" not in page

    def test_an_earlier_runs_paper_does_not_make_it_a_written_paper(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        (tmp_path / "paper.tex").write_text("\\documentclass{article}", encoding="utf-8")
        page = build_run_outcome(str(tmp_path), refused=self.REFUSAL, completed_stages=["FORMULATING", "WRITING"])
        assert "## This start was refused; nothing ran." in page
        assert "A paper was written" not in page and "did not pass the checks" not in page
        assert "Paper files from before this start are in this folder. They are not from this start." in page
        assert "- `paper.pdf`: a PDF from before this start" in page

    def test_an_empty_refusal_text_is_not_a_refusal(self, tmp_path: Path) -> None:
        assert "This start was refused" not in build_run_outcome(str(tmp_path), refused="  ")


class TestTheFactsOnThePage:
    def test_the_whole_question_is_printed(self, tmp_path: Path) -> None:
        long_question = "Does the scale work? " + "It asks about item " + ", ".join("part %d" % i for i in range(200)) + "."
        assert len(long_question) > 1500
        page = build_run_outcome(str(tmp_path), research_spec={"research_question": long_question})
        assert long_question in page

    def test_a_free_text_question_is_shown_when_no_spec_was_written(self, tmp_path: Path) -> None:
        page = build_run_outcome(str(tmp_path), user_prompt="How does math self-efficacy differ by SES and gender?")
        assert "How does math self-efficacy differ by SES and gender?" in page

    def test_an_unknown_kind_of_study_is_printed_as_recorded(self, tmp_path: Path) -> None:
        page = build_run_outcome(str(tmp_path), task_type="descriptive_comparison", dataset="ecls_k_1998")
        assert "descriptive_comparison" in page and "ecls_k_1998" in page

    def test_every_kind_the_pipeline_runs_has_plain_words(self) -> None:
        from src.task_template import _TASK_REGISTRY

        assert set(_TASK_REGISTRY) == set(run_outcome.STUDY_KINDS)

    def test_a_state_is_named_plainly_whatever_its_type(self) -> None:
        assert state_text(PipelineState.ABORTED) == "ABORTED"
        assert state_text("PipelineState.ABORTED") == "ABORTED"
        assert state_text("INCOMPLETE") == "INCOMPLETE"
        assert state_text(None) == ""


class TestWriting:
    def test_the_page_is_written_into_the_run_folder(self, tmp_path: Path) -> None:
        _status(tmp_path, {"released": False, "reason": "stopped", "analysis": {"stage_reached": "pre-WRITING"}})
        path = write_run_outcome(str(tmp_path), research_spec=SPEC)
        assert path == str(tmp_path / OUTCOME_FILE)
        assert (tmp_path / OUTCOME_FILE).read_text(encoding="utf-8").startswith("# What this run did")

    def test_a_missing_folder_gives_no_page_and_no_error(self, tmp_path: Path) -> None:
        assert write_run_outcome(str(tmp_path / "absent")) is None
        assert write_run_outcome("") is None

    @pytest.mark.parametrize(
        "payload",
        [
            "{not json",
            json.dumps(["a", "list"]),
            json.dumps({"released": False, "analysis": "a string", "errors": 7, "release": "none", "reason": 3}),
            json.dumps({"released": False, "release": {"signals": "text"}, "errors": {"a": 1}}),
        ],
    )
    def test_an_odd_status_file_still_gives_a_page(self, tmp_path: Path, payload: str) -> None:
        (tmp_path / "run_status.json").write_text(payload, encoding="utf-8")
        assert write_run_outcome(str(tmp_path)) == str(tmp_path / OUTCOME_FILE)
        assert "## The run stopped before a paper was written." in (tmp_path / OUTCOME_FILE).read_text(encoding="utf-8")

    def test_it_writes_one_file_and_changes_no_other(self, tmp_path: Path) -> None:
        _pdf(tmp_path)
        _status(tmp_path, {"released": True, "reason": ""})
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        write_run_outcome(str(tmp_path))
        after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        assert set(after) - set(before) == {OUTCOME_FILE}
        assert all(after[name] == data for name, data in before.items())

    def test_a_second_ending_replaces_the_page(self, tmp_path: Path) -> None:
        write_run_outcome(str(tmp_path), stop_reason="first")
        write_run_outcome(str(tmp_path), stop_reason="second")
        text = (tmp_path / OUTCOME_FILE).read_text(encoding="utf-8")
        assert "second" in text and "first" not in text


class _FakeOrchestrator:
    """Stands in for the pipeline. It makes no call; what run() does is set by the test."""

    built = 0
    behaviour = "abort"

    def __init__(self, ctx: Any, config: dict, config_path: str | None = None) -> None:
        type(self).built += 1
        self.ctx = ctx
        Path(ctx.output_dir).mkdir(parents=True, exist_ok=True)

    def run(self, user_prompt: str | None = None) -> Any:
        folder = Path(self.ctx.output_dir)
        self.ctx.completed_stages = ["FORMULATING"]
        if type(self).behaviour == "raise":
            # What Orchestrator.run does when its state machine raises: it records
            # the raise, ends in ABORTED, writes the terminal status, and re-raises.
            error = RuntimeError("the analysis frame has no rows")
            self.ctx.errors = ["pipeline raised: RuntimeError: the analysis frame has no rows"]
            self.ctx.current_state = PipelineState.ABORTED
            _status(
                folder,
                {
                    "released": False,
                    "reason": "RuntimeError: the analysis frame has no rows",
                    "status_written_by": "terminal_writer",
                    "terminal_state": "ABORTED",
                    "errors": list(self.ctx.errors),
                    "analysis": {"stage_reached": "pre-WRITING"},
                    "release": {"signals": []},
                },
            )
            raise error
        self.ctx.current_state = PipelineState.ABORTED
        self.ctx.errors = ["the data stage could not build an analytic sample"]
        _status(
            folder,
            {
                "released": False,
                "reason": "ENGINEERING failed after its retries",
                "status_written_by": "terminal_writer",
                "terminal_state": "ABORTED",
                "errors": list(self.ctx.errors),
                "analysis": {"stage_reached": "pre-WRITING"},
                "release": {"signals": []},
            },
        )
        return self.ctx


@pytest.fixture()
def entry_point(tmp_path: Path, monkeypatch):
    """main() with a stand-in pipeline, a temporary config and a temporary raw-data folder.

    Two things keep this from starting a real run: main() reaches the pipeline
    only through the module name the stand-in replaces, and the suite's
    offline guard (tests/conftest.py) refuses network connections in this
    process.
    """
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw = tmp_path / "raw"
    raw.mkdir()
    config["paths"]["raw_data"] = str(raw)
    config["paths"]["output_base"] = str(tmp_path / "out")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_dir = tmp_path / "out" / "run"
    _FakeOrchestrator.built = 0
    _FakeOrchestrator.behaviour = "abort"
    monkeypatch.setattr(main_module, "Orchestrator", _FakeOrchestrator)
    monkeypatch.setattr(
        sys,
        "argv",
        ["edm-ars", "--config", str(config_path), "--output-dir", str(run_dir), "--prompt", "Does X predict Y?"],
    )

    def with_data() -> None:
        from src.dataset_adapter import create_dataset_adapter

        (raw / create_dataset_adapter("hsls09_public").get_raw_data_filename()).write_text("STU_ID\n1\n", encoding="utf-8")

    return run_dir, with_data


class TestTheEntryPoint:
    def test_a_run_that_aborts_gets_its_page_and_its_exit_code(self, entry_point, capsys) -> None:
        run_dir, with_data = entry_point
        with_data()
        code = main_module.main()
        assert _FakeOrchestrator.built == 1
        assert code == 3
        page = (run_dir / OUTCOME_FILE).read_text(encoding="utf-8")
        assert "## The run stopped before a paper was written." in page
        assert "**What stopped it:** ENGINEERING failed after its retries" in page
        assert "- **The data:** hsls09_public" in page
        assert "Does X predict Y?" in page
        assert "- Final state: ABORTED" in page and "PipelineState" not in page
        assert "Outcome page: " + str(run_dir / OUTCOME_FILE) in capsys.readouterr().out

    def test_a_run_that_raises_gets_its_page_and_the_error_still_goes_up(self, entry_point) -> None:
        run_dir, with_data = entry_point
        with_data()
        _FakeOrchestrator.behaviour = "raise"
        with pytest.raises(RuntimeError, match="the analysis frame has no rows"):
            main_module.main()
        page = (run_dir / OUTCOME_FILE).read_text(encoding="utf-8")
        assert "## The run stopped before a paper was written." in page
        assert "**What stopped it:** RuntimeError: the analysis frame has no rows" in page
        assert "- Final state: ABORTED" in page
        # The pipeline's own record of the raise is shown once; the entry point adds no second copy.
        assert page.count("RuntimeError: the analysis frame has no rows") == 2
        assert page.count("- pipeline raised: RuntimeError: the analysis frame has no rows") == 1

    def test_a_start_refused_for_missing_data_says_so_in_the_folder(self, entry_point) -> None:
        run_dir, _with_data = entry_point
        with pytest.raises(SystemExit) as caught:
            main_module.main()
        assert "Raw data not found" in str(caught.value)
        page = (run_dir / OUTCOME_FILE).read_text(encoding="utf-8")
        assert "## This start was refused; nothing ran." in page
        assert "Raw data not found:" in page
        assert "No API call has been made." in page

    def test_a_refused_start_writes_no_page_into_a_folder_with_an_earlier_status(self, entry_point) -> None:
        run_dir, _with_data = entry_point
        run_dir.mkdir(parents=True)
        _status(run_dir, {"released": True, "reason": ""})
        with pytest.raises(SystemExit):
            main_module.main()
        assert not (run_dir / OUTCOME_FILE).exists()

    def test_a_page_that_cannot_be_written_changes_no_result_and_is_said(self, entry_point, monkeypatch, capsys) -> None:
        run_dir, with_data = entry_point
        with_data()

        def broken(*_args: Any, **_kwargs: Any) -> str:
            raise OSError("disk full")

        monkeypatch.setattr(main_module, "write_run_outcome", broken)
        code = main_module.main()
        assert code == 3
        assert not (run_dir / OUTCOME_FILE).exists()
        assert "Outcome page: could not be written" in capsys.readouterr().err
