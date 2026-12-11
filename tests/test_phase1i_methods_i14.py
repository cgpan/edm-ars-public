"""PHASE1I I14 (K1, K2): Critic major issues that name a number.

Production path, replayed on x1mtheff_x4college's own recorded round-2
artifacts (output/p1h_smoke_r2_x1mtheff_x4college_r1): the recorded Critic
review_report names the broken standard error (se = 0.1189 against 0.0062), the
recorded results.json holds that value at estimates.M1.se, and the orchestrator
must record the issue as NOT ADDRESSED when the revision cycle leaves the number
unchanged, give the next attempt the diagnosis with that fact, and carry the
open issue into the release record with its before/after values and where the
number appears in the released PDF.

K1: the release reason says the UNVERIFIED notice is in review_packet.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
CELL = REPO / "output" / "p1h_smoke_r2_x1mtheff_x4college_r1"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recorded() -> dict:
    for name in ("review_report.json", "results.json", "paper.tex"):
        if not (CELL / name).exists():
            pytest.skip("the round-2 x4college cell is not in this checkout")
    return {
        "review_report": _read_json(CELL / "review_report.json"),
        "results": _read_json(CELL / "results.json"),
    }


class TestNumberedIssues:
    def test_the_recorded_critic_issue_names_the_broken_standard_error(
        self, recorded: dict
    ) -> None:
        from src.critic_open_issues import numbered_issues

        issues = numbered_issues(recorded["review_report"])
        assert issues
        target = [
            issue
            for issue in issues
            if issue["category"] == "implausible_standard_error"
        ]
        assert target, "the recorded Critic named the standard error"
        texts = {number["text"] for number in target[0]["numbers"]}
        assert "0.1189" in texts
        assert target[0]["severity"] == "major"
        assert "0.1189" in target[0]["diagnosis"]

    def test_the_named_number_is_located_at_its_artifact_path(
        self, recorded: dict
    ) -> None:
        from src.critic_open_issues import attach_initial_values, numbered_issues

        issues = numbered_issues(recorded["review_report"])
        target = next(
            issue for issue in issues if issue["category"] == "implausible_standard_error"
        )
        attached = attach_initial_values(
            [target], {"results.json": recorded["results"]}
        )[0]
        se = next(
            number for number in attached["numbers"] if number["text"] == "0.1189"
        )
        assert se["artifact"] == "results.json"
        assert se["artifact_path"] == "estimates.M1.se"
        assert se["value_before"] == pytest.approx(0.11894202884582221)


class TestRevisionComparisons:
    def test_an_unchanged_number_is_not_addressed_and_reaches_the_next_attempt(
        self, recorded: dict
    ) -> None:
        from src.critic_open_issues import (
            attach_initial_values,
            compare_with_previous,
            numbered_issues,
            unchanged_diagnosis_block,
        )

        issues = numbered_issues(recorded["review_report"])
        target = next(
            issue for issue in issues if issue["category"] == "implausible_standard_error"
        )
        pending = attach_initial_values(
            [target], {"results.json": recorded["results"]}
        )
        # The revision cycle ran but the analysis artifacts are unchanged.
        compared = compare_with_previous(
            pending, {"results.json": recorded["results"]}
        )
        assert compared[0]["status"] == "not_addressed"
        assert compared[0]["addressed"] is False
        se = next(
            number for number in compared[0]["numbers"] if number["text"] == "0.1189"
        )
        assert se["value_after"] == pytest.approx(se["value_before"])
        assert se["addressed"] is False
        block = unchanged_diagnosis_block(compared)
        assert "UNCHANGED NUMBER(S)" in block
        assert "0.1189" in block
        assert "estimates.M1.se" in block
        # The next attempt gets the Critic's own diagnosis, verbatim.
        assert target["diagnosis"][:60] in block

    def test_a_changed_number_is_addressed(self, recorded: dict) -> None:
        from src.critic_open_issues import (
            attach_initial_values,
            compare_with_previous,
            numbered_issues,
            unchanged_diagnosis_block,
        )

        issues = numbered_issues(recorded["review_report"])
        target = next(
            issue for issue in issues if issue["category"] == "implausible_standard_error"
        )
        pending = attach_initial_values(
            [target], {"results.json": recorded["results"]}
        )
        fixed = json.loads(json.dumps(recorded["results"]))
        fixed["estimates"]["M1"]["se"] = 0.0068
        compared = compare_with_previous(pending, {"results.json": fixed})
        assert compared[0]["status"] == "addressed"
        assert unchanged_diagnosis_block(compared) == ""

    def test_a_number_that_never_located_in_the_artifacts_stays_open(
        self, recorded: dict
    ) -> None:
        from src.critic_open_issues import attach_initial_values, compare_with_previous

        issue = {
            "issue_id": "analysis_review.0.unknown_number",
            "section": "analysis_review",
            "index": 0,
            "severity": "major",
            "category": "unknown_number",
            "diagnosis": "the value 1234.5678 is implausible",
            "recommendation": "",
            "target_agent": "Analyst",
            "numbers": [{"text": "1234.5678", "value": 1234.5678}],
        }
        pending = attach_initial_values([issue], {"results.json": recorded["results"]})
        assert pending[0]["numbers"][0]["artifact_path"] is None
        compared = compare_with_previous(
            pending, {"results.json": recorded["results"]}
        )
        assert compared[0]["status"] == "not_addressed"


class TestReleaseRecord:
    def test_the_open_issue_carries_before_after_and_where_in_the_pdf(
        self, recorded: dict
    ) -> None:
        from src.critic_open_issues import (
            attach_initial_values,
            build_record,
            compare_with_previous,
            numbered_issues,
            open_issues_for_release,
        )

        issues = numbered_issues(recorded["review_report"])
        history = attach_initial_values(
            issues, {"results.json": recorded["results"]}
        )
        history = compare_with_previous(
            history, {"results.json": recorded["results"]}
        )
        paper_tex = (CELL / "paper.tex").read_text(encoding="utf-8", errors="replace")
        record = build_record(
            history,
            cycle=2,
            paper_tex=paper_tex,
            pdf_path=str(CELL / "paper.pdf"),
        )
        assert record["schema"] == "critic-open-issues"
        assert record["counts"]["n_open"] > 0
        assert record["counts"]["n_not_addressed"] > 0
        release = open_issues_for_release(record)
        se_issue = next(
            issue
            for issue in release["open_issues"]
            if issue["category"] == "implausible_standard_error"
        )
        assert se_issue["status"] == "not_addressed"
        se_number = next(
            number for number in se_issue["numbers"] if number["text"] == "0.1189"
        )
        assert se_number["value_before"] == pytest.approx(0.11894202884582221)
        assert se_number["value_after"] == pytest.approx(se_number["value_before"])
        assert se_number["addressed"] is False
        assert se_issue["where_in_pdf"], "the released manuscript locates the number"

    def test_the_orchestrator_tracks_the_number_across_a_revision_cycle(
        self, recorded: dict, tmp_path: Path
    ) -> None:
        from unittest.mock import MagicMock

        from src import orchestrator

        review_report = json.loads(json.dumps(recorded["review_report"]))
        # Phase 1i P0 (round-1 record): revision_instructions is the agent ->
        # instruction MAPPING the Critic validates and the revision cascade
        # reads with .get(agent). The round-1 injection flattened it into a
        # str, which crashed cycle-2 revisions; the fix appends the diagnosis
        # to the issue's target agent entry instead.
        review_report["revision_instructions"] = {
            "ProblemFormulator": None,
            "DataEngineer": None,
            "Analyst": "regenerate the analysis",
        }
        fake = SimpleNamespace()
        fake.ctx = SimpleNamespace(
            output_dir=str(tmp_path),
            results_object=json.loads(json.dumps(recorded["results"])),
            data_report={},
            revision_cycle=1,
            review_report=review_report,
        )
        fake._log = MagicMock()
        # Cycle 1: the Critic's issues are captured with their values before
        # the cycle.
        orchestrator.Orchestrator._update_critic_open_issues(fake, "REVISE")
        record_path = tmp_path / "critic_open_issues.json"
        assert record_path.exists()
        first = _read_json(record_path)
        assert first["counts"]["n_numbered"] >= 1
        assert not first["counts"]["n_not_addressed"]  # nothing compared yet
        # Cycle 2: the revision ran, the numbers did not change.
        fake.ctx.revision_cycle = 2
        orchestrator.Orchestrator._update_critic_open_issues(fake, "REVISE")
        second = _read_json(record_path)
        assert second["counts"]["n_not_addressed"] >= 1
        instructions = fake.ctx.review_report["revision_instructions"]
        assert isinstance(instructions, dict), type(instructions)
        assert instructions["Analyst"].startswith("regenerate the analysis")
        injected_text = " | ".join(
            str(value) for value in instructions.values() if value
        )
        assert "UNCHANGED NUMBER(S)" in injected_text
        assert "estimates.M1.se" in injected_text
        number_check = fake.ctx.review_report["critic_number_check"]
        assert number_check["injected_into_next_revision"] is True
        assert number_check["n_not_addressed"] >= 1
        # The fix changes the number: the issue is addressed, no injection.
        fake.ctx.results_object["estimates"]["M1"]["se"] = 0.0068
        fake.ctx.revision_cycle = 3
        orchestrator.Orchestrator._update_critic_open_issues(fake, "REVISE")
        third = _read_json(record_path)
        se_issue = next(
            issue
            for issue in third["issues"]
            if issue["category"] == "implausible_standard_error"
        )
        assert se_issue["status"] == "addressed"


def test_k1_the_release_reason_says_the_unverified_notice_is_in_the_review_packet() -> None:
    from src.release import decide_release

    decision = decide_release(critic_unverified=True)
    assert "review_packet.md" in decision.reason
    assert "UNVERIFIED" in decision.reason
    assert "manuscript carries UNVERIFIED" not in decision.reason
