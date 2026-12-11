"""Phase 1b modules: jargon, review packet, collinearity, preflight, decisions.

Each test pins a failure the owner found in a delivered paper, not an
implementation detail.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.collinearity import analyse, check_and_repair
from src.jargon import rewrite_jargon
from src.preflight import Problem, Preflight, run_preflight
from src.review_packet import (
    collect_issues,
    save_unresolved_pdf,
    unresolved_criticals,
    write_review_packet,
    write_unresolved_issues,
)


class TestJargon:
    def test_a_spec_code_becomes_plain_language(self) -> None:
        out, changes = rewrite_jargon("Following IDF-02 and ESC-07 we retained X.")
        assert "IDF-02" not in out and "ESC-07" not in out
        assert "pre-specified analysis step" in out
        assert changes

    def test_a_file_name_in_prose_becomes_words(self) -> None:
        out, _ = rewrite_jargon("The value is recorded in results.json and checked.")
        assert "results.json" not in out
        assert "the analysis output" in out

    def test_certified_wrapper_becomes_analysis_functions(self) -> None:
        out, _ = rewrite_jargon("The certified psychometrics wrapper could not fit this.")
        assert "certified" not in out
        assert "analysis functions" in out

    def test_pre_registered_is_not_claimed(self) -> None:
        out, _ = rewrite_jargon("The analysis was pre-registered.")
        assert "pre-registered" not in out
        # The fix trial (2026-11-13): one word, which also fits before a noun.
        assert out == "The analysis was pre-specified."

    def test_protocol_tiers_become_exclusion_criteria(self) -> None:
        out, _ = rewrite_jargon("The protocol's tier-3 rules removed 412 students.")
        assert "tier-3" not in out
        assert "pre-specified exclusion criteria" in out

    def test_command_arguments_are_not_rewritten(self) -> None:
        source = r"See \texttt{results.json} and \varname{IDF-02}."
        out, changes = rewrite_jargon(source)
        assert out == source
        assert changes == []

    def test_math_is_not_rewritten(self) -> None:
        source = r"$\alpha_{IDF-02} = 0.9$"
        out, _ = rewrite_jargon(source)
        assert out == source


class TestReviewPacket:
    def _status(self) -> dict:
        return {
            "released": False,
            "reason": "blocked by primary_analysis_failed",
            "blocking_mode": "codes",
            "release": {
                "signals": [
                    {"code": "primary_analysis_failed", "blocking": True, "text": "no estimate"}
                ]
            },
        }

    def _review(self) -> dict:
        return {
            "overall_verdict": "REVISE",
            "effective_verdict": "REVISE",
            "overall_quality_score": 5,
            "unverified": True,
            "analysis_review": {
                "issues": [
                    {"severity": "critical", "description": "the GRM arm never ran"},
                    {"severity": "minor", "description": "a table is misaligned"},
                ]
            },
            "revision_instructions": {"Analyst": "install the package and re-run"},
        }

    def test_issues_are_collected_with_their_dimension(self) -> None:
        issues = collect_issues(self._review())
        assert [i["dimension"] for i in issues] == ["analysis", "analysis"]

    def test_only_critical_issues_are_unresolved(self) -> None:
        criticals = unresolved_criticals(self._review())
        assert len(criticals) == 1
        assert "GRM" in criticals[0]["description"]

    def test_the_packet_records_the_decision_and_the_critic(self, tmp_path: Path) -> None:
        path = write_review_packet(
            str(tmp_path),
            status=self._status(),
            findings=[],
            review_report=self._review(),
            journal_format={"passed": False, "error_codes": ["JF_MISSING_METHOD"]},
            latex_repair={"errors_after": 0, "errors_before": 2, "escapes": 3, "rounds": 1},
        )
        text = Path(path).read_text()
        assert "primary_analysis_failed" in text
        assert "REVISE" in text
        assert "JF_MISSING_METHOD" in text
        assert "LaTeX: 0 error(s) after repair" in text

    def test_unresolved_issues_names_what_survived(self, tmp_path: Path) -> None:
        path = write_unresolved_issues(
            str(tmp_path),
            review_report=self._review(),
            status=self._status(),
            run_dir="/run/x",
        )
        text = Path(path).read_text()
        assert "not** a finished paper" in text or "not a finished paper" in text
        assert "the GRM arm never ran" in text
        assert "a table is misaligned" not in text

    def test_the_draft_is_saved_under_its_own_name(self, tmp_path: Path) -> None:
        (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4 body")
        saved = save_unresolved_pdf(str(tmp_path))
        assert saved and Path(saved).name == "paper_draft_unresolved.pdf"
        assert Path(saved).read_bytes() == b"%PDF-1.4 body"


class TestCollinearity:
    def _rows(self, n: int = 120) -> list[dict]:
        import random

        rng = random.Random(7)
        rows = []
        for _ in range(n):
            a = rng.gauss(0, 1)
            rows.append({"a": a, "b": a, "c": rng.gauss(0, 1), "const": 3})
        return rows

    def test_a_perfectly_collinear_pair_loses_one_column(self) -> None:
        rows = self._rows()
        keep, report = analyse(rows, ["a", "b", "c", "const"])
        assert len(keep) == 2
        assert "const" in [d["column"] for d in report.dropped] or "const" not in keep
        assert report.dropped

    def test_a_protected_column_is_never_dropped(self) -> None:
        rows = self._rows()
        keep, _ = analyse(rows, ["a", "b", "c"], protected=("b",))
        assert "b" in keep

    def test_a_constant_column_is_dropped(self) -> None:
        rows = self._rows()
        _keep, report = analyse(rows, ["c", "const"])
        assert any(d["column"] == "const" for d in report.dropped)

    def test_repair_rewrites_the_csv_and_records_a_report(self, tmp_path: Path) -> None:
        import csv

        path = tmp_path / "train_X.csv"
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["a", "b", "c"])
            writer.writeheader()
            for row in self._rows():
                writer.writerow({k: row[k] for k in ("a", "b", "c")})
        report = check_and_repair(str(tmp_path))
        assert report is not None and report.dropped
        with open(path, newline="") as fh:
            header = next(csv.reader(fh))
        assert len(header) == 2
        assert (tmp_path / "collinearity_report.json").exists()

    def test_no_design_matrix_is_none(self, tmp_path: Path) -> None:
        assert check_and_repair(str(tmp_path)) is None


class TestPreflight:
    def test_a_disabled_sandbox_is_a_blocking_problem(self) -> None:
        result = run_preflight({"sandbox": {"enabled": False}}, task_type="prediction", check_docker=True)
        assert not result.ok
        assert any(p.component == "docker" for p in result.blocking)

    def test_missing_tex_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.preflight as preflight

        monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
        problems = preflight._tex_problems()
        assert {p.component for p in problems} == {"tex"}

    def test_an_enabled_gate_without_lsar_home_is_a_problem(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LSAR_HOME", raising=False)
        import src.preflight as preflight

        problem = preflight._lsar_problem({"review_gate": {"enabled": True}})
        assert problem is not None and "LSAR_HOME" in problem.detail

    def test_a_disabled_gate_checks_nothing(self) -> None:
        import src.preflight as preflight

        assert preflight._lsar_problem({"review_gate": {"enabled": False}}) is None

    def test_the_summary_names_the_blocking_components(self) -> None:
        result = Preflight(problems=[Problem("docker", "no daemon")])
        assert "docker: no daemon" in result.summary()
        assert result.to_dict()["ok"] is False
