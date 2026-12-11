r"""A journal-venue run must never compile the ACM conference template.

Root cause, 2026-11-01. Every Phase 1 paper was \documentclass[sigconf]{acmart}
while the pipeline believed it was writing for a journal. Three defects
composed:

1. src/venues.py::resolve_venue fell back to review_gate.venue, and the
   shipped config has review_gate.venue: EDM. The review gate's venue decided
   the manuscript's style.
2. src/agents/writer.py let that resolved profile override an explicit
   writer.venue_format: journal.
3. The journal template path read the paper_template_v2 key (an acmart file),
   the missing-template fallback was an acmart stub, and an unknown venue name
   resolved to None (conference) instead of failing.

Each test below fails if one of those comes back. The compile test at the end
is the end-to-end version: it typesets the template a journal run selects and
asserts the document class in the resulting source is apa7.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from src.agents.writer import Writer
from src.context import PipelineContext
from src.journal_format import check_journal_format
from src.orchestrator import journal_format_status
from src.venues import (
    TemplateStyleError,
    load_venue,
    resolve_gate_venue,
    resolve_venue,
)

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
ACMTEMPLATE = ROOT / "templates" / "paper_template_v2.tex"
JOURNAL_TEMPLATE = ROOT / "templates" / "paper_template_journal.tex"


def _writer(tmp_path: Path, config: dict) -> Writer:
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path=str(tmp_path / "raw.csv"),
        output_dir=str(tmp_path),
    )
    with patch("anthropic.Anthropic"):
        return Writer(ctx, "writer", config)


def _config(venue: str | None = None, paths: dict | None = None) -> dict:
    return {
        "models": {"writer": "deepseek-v4-pro"},
        "llm_provider": "deepseek",
        "deepseek": {"models": {"writer": "deepseek-v4-pro"}},
        "pipeline": {"random_state": 42},
        "paths": paths or {"agent_prompts": "agent_prompts/"},
        "sandbox": {"enabled": False},
        "writer": {"outline_first": True} if venue is None else {"outline_first": True, "venue": venue},
    }


class TestShippedConfig:
    def test_the_shipped_config_writes_for_a_journal(self) -> None:
        profile = resolve_venue(SHIPPED_CONFIG)
        assert profile is not None
        assert profile.style == "journal"
        assert profile.required_class == "apa7"

    def test_the_shipped_gate_reviews_under_the_manuscript_venue(self) -> None:
        venue, profile = resolve_gate_venue(SHIPPED_CONFIG)
        assert profile is not None
        assert venue == profile.lsar_venue
        assert venue != "EDM"


class TestResolutionRootCause:
    def test_the_gate_venue_does_not_decide_the_manuscript_style(self) -> None:
        """Defect 1: review_gate.venue used to be the fallback."""
        assert resolve_venue({"review_gate": {"venue": "EDM"}}) is None

    def test_the_writer_venue_still_wins_over_the_gate(self) -> None:
        profile = resolve_venue(
            {"writer": {"venue": "JEDM"}, "review_gate": {"venue": "EDM"}}
        )
        assert profile is not None and profile.name == "JEDM"

    def test_an_unloadable_venue_raises_instead_of_degrading_to_conference(self) -> None:
        """Defect 3: a typo used to mean ACM output, silently."""
        from src.venues import VenueError

        with pytest.raises(VenueError, match="available"):
            resolve_venue({"writer": {"venue": "AERA_OPNE"}})

    def test_the_gate_follows_the_manuscript_profile(self) -> None:
        venue, profile = resolve_gate_venue(
            {"writer": {"venue": "JLA"}, "review_gate": {"venue": "EDM"}}
        )
        assert profile is not None
        assert venue == "JLA"


class TestWriterTemplateChoice:
    def test_a_journal_venue_run_selects_the_apa7_template(self, tmp_path: Path) -> None:
        """Defect 2: an explicit journal format used to be overwritten."""
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        style, profile = writer._resolve_writing_style()
        assert style == "journal"
        assert profile is not None and profile.name == "AERA_OPEN"
        template = writer._template_for_style(style, profile)
        assert "{acmart}" not in template
        assert "apa7" in template.split(r"\begin{document}", 1)[0]

    def test_an_explicit_journal_format_is_honoured_without_a_profile(
        self, tmp_path: Path
    ) -> None:
        config = _config()
        config["writer"]["venue_format"] = "journal"
        writer = _writer(tmp_path, config)
        style, profile = writer._resolve_writing_style()
        assert style == "journal" and profile is None
        assert "apa7" in writer._template_for_style("journal")

    def test_a_journal_run_that_reads_the_acmart_template_is_refused(
        self, tmp_path: Path
    ) -> None:
        """The exact misconfiguration: journal style + the v2 key."""
        writer = _writer(
            tmp_path,
            _config(
                venue="AERA_OPEN",
                paths={
                    "agent_prompts": "agent_prompts/",
                    "paper_template_journal": "templates/paper_template_v2.tex",
                },
            ),
        )
        with pytest.raises(TemplateStyleError, match="ACM class"):
            writer._template_for_style("journal")

    def test_a_missing_journal_template_is_refused_not_stubbed(
        self, tmp_path: Path
    ) -> None:
        writer = _writer(
            tmp_path,
            _config(
                venue="AERA_OPEN",
                paths={
                    "agent_prompts": "agent_prompts/",
                    "paper_template_journal": "templates/does_not_exist.tex",
                },
            ),
        )
        with pytest.raises(TemplateStyleError, match="not found"):
            writer._load_template(version="journal")

    def test_the_conference_path_still_loads_acmart(self, tmp_path: Path) -> None:
        writer = _writer(tmp_path, _config(venue="EDM"))
        style, profile = writer._resolve_writing_style()
        assert style == "conference"
        assert "{acmart}" in writer._template_for_style(style, profile)


class TestJournalPromptLimits:
    def test_the_abstract_range_comes_from_the_venue(self, tmp_path: Path) -> None:
        """AERA Open caps the abstract at 150 words; asking for 150-250
        would have made every journal manuscript fail the venue's own limit."""
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        low, high = writer._journal_abstract_range(load_venue("AERA_OPEN"))
        assert high == 150
        assert low < high

    def test_a_profile_without_a_limit_uses_the_default(self, tmp_path: Path) -> None:
        from src.venues import parse_profile

        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        bare = parse_profile({"name": "X", "style": "journal", "template": "t.tex"})
        assert writer._journal_abstract_range(bare) == writer.JOURNAL_ABSTRACT_WORDS

    def test_the_section_plan_is_the_venue_structure(self, tmp_path: Path) -> None:
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        plan = writer._journal_sections(load_venue("AERA_OPEN"))
        names = [n.lower() for n, _ in plan]
        assert len(plan) >= 4
        assert any("literature" in n for n in names)
        assert any("method" in n for n in names)
        assert any("result" in n for n in names)
        assert any("discussion" in n for n in names)

    def test_the_shipped_aera_plan_fits_the_verified_word_band(self) -> None:
        profile = load_venue("AERA_OPEN")
        total = sum(s.words for s in profile.structure)
        assert profile.body_words_min <= total <= profile.body_words_max


class TestStatusRecord:
    def test_the_check_is_recorded_for_a_journal_run(self, tmp_path: Path) -> None:
        tex = JOURNAL_TEMPLATE.read_text().replace(
            "%%PLACEHOLDER:PAPER_BODY%%", r"\section{Introduction}Text."
        )
        (tmp_path / "paper.tex").write_text(tex)
        status = journal_format_status(_config(venue="AERA_OPEN"), str(tmp_path))
        assert status["ran"] is True
        assert "error_codes" in status and "metrics" in status
        assert (tmp_path / "journal_format.json").exists()

    def test_a_conference_run_is_reported_as_not_applicable(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text(ACMTEMPLATE.read_text())
        status = journal_format_status(_config(venue="EDM"), str(tmp_path))
        assert status["ran"] is False
        assert "not applicable" in status["reason"]

    def test_the_archived_acm_paper_fails_the_check(self) -> None:
        archived = ROOT / "output" / "run_20261031_213952" / "paper.tex"
        if not archived.exists():
            pytest.skip("archived ACM run not present in this checkout")
        report = check_journal_format(archived.read_text(), load_venue("AERA_OPEN"))
        assert report.passed is False
        assert "JF_WRONG_CLASS" in report.codes
        assert "JF_TWO_COLUMN" in report.codes
        assert "JF_ACM_ELEMENT" in report.codes


@pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="pdflatex is not on PATH"
)
class TestCompiledOutput:
    def test_the_template_a_journal_run_selects_compiles_as_apa7(
        self, tmp_path: Path
    ) -> None:
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        style, profile = writer._resolve_writing_style()
        template = writer._template_for_style(style, profile)
        filled = (
            template.replace("%%PLACEHOLDER:TITLE%%", "T")
            .replace("%%PLACEHOLDER:SHORTTITLE%%", "S")
            .replace("%%PLACEHOLDER:AUTHORS%%", "EDM-ARS")
            .replace("%%PLACEHOLDER:ABSTRACT%%", "A")
            .replace("%%PLACEHOLDER:KEYWORDS%%", "k")
            .replace("%%PLACEHOLDER:PAPER_BODY%%", r"\section{Introduction}Text.")
        )
        (tmp_path / "p.tex").write_text(filled)
        # numbers.tex is an unconditional include since Phase 1c §2.1.
        (tmp_path / "numbers.tex").write_text("% test fixture\n")
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "p.tex"],
            cwd=tmp_path,
            capture_output=True,
            timeout=180,
        )
        log = (tmp_path / "p.log").read_text(errors="replace")
        assert (tmp_path / "p.pdf").exists(), log[-800:]
        assert result.returncode in (0, 1)
        assert "{acmart}" not in filled
        assert "apa7" in filled.split(r"\begin{document}", 1)[0]


class TestSectionIntegrity:
    """A planned section must exist in the assembled manuscript.

    Observed 2026-11-01: a COMPLETED journal run
    (journal2_treatment_psy_els_mathse_calibration_r2) shipped without a
    Discussion and without a Limitations section. The sectionwise Writer
    accepted whatever came back from each call, so a response that carried the
    previous section's heading (or none) merged into that section and the
    planned section vanished -- while the run still reported COMPLETED.
    """

    def _writer_with(self, tmp_path: Path, responses: list[str]) -> Writer:
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        it = iter(responses)
        writer._call_llm_recovering = lambda *a, **k: next(it)  # type: ignore[assignment]
        return writer

    def test_a_wrong_section_heading_is_renamed(self, tmp_path: Path) -> None:
        profile = load_venue("AERA_OPEN")
        plan = [name for name, _ in Writer._journal_sections(None, profile)]
        front = r"\title{T}\begin{abstract}A short abstract.\end{abstract}"
        bodies = []
        for i, name in enumerate(plan):
            # the third section comes back titled as the second
            title = plan[1] if i == 2 else name
            bodies.append(f"\\section{{{title}}}\nText of section {i}.")
        writer = self._writer_with(tmp_path, [front, *bodies, "@article{x}"])
        tex, _bib = writer._run_journal_sectionwise("ctx", "", profile=profile)
        for name in plan:
            assert f"\\section{{{name}}}" in tex, f"{name} missing from the manuscript"

    def test_an_empty_section_is_retried_once(self, tmp_path: Path) -> None:
        profile = load_venue("AERA_OPEN")
        plan = [name for name, _ in Writer._journal_sections(None, profile)]
        front = r"\title{T}\begin{abstract}A short abstract.\end{abstract}"
        bodies = [f"\\section{{{name}}}\nText." for name in plan]
        # the first section comes back empty, then its retry succeeds
        responses = [front, "", bodies[0], *bodies[1:], "@article{x}"]
        writer = self._writer_with(tmp_path, responses)
        calls = {"n": 0}
        original = writer._call_llm_recovering

        def counting(*a, **k):
            calls["n"] += 1
            return original(*a, **k)

        writer._call_llm_recovering = counting  # type: ignore[assignment]
        tex, _bib = writer._run_journal_sectionwise("ctx", "", profile=profile)
        # front + one section per plan + one retry + bibliography
        assert calls["n"] == 1 + len(plan) + 1 + 1
        for name in plan:
            assert f"\\section{{{name}}}" in tex

    def test_the_obligations_reach_the_prompt(self, tmp_path: Path) -> None:
        profile = load_venue("AERA_OPEN")
        plan = [name for name, _ in Writer._journal_sections(None, profile)]
        front = r"\title{T}\begin{abstract}A.\end{abstract}"
        bodies = [f"\\section{{{name}}}\nText." for name in plan]
        prompts: list[str] = []
        writer = _writer(tmp_path, _config(venue="AERA_OPEN"))
        it = iter([front, *bodies, "@article{x}"])

        def capture(*a, **k):
            prompts.append(str(a[0]))
            return next(it)

        writer._call_llm_recovering = capture  # type: ignore[assignment]
        writer._run_journal_sectionwise("ctx", "", profile=profile)
        joined = "\n".join(prompts)
        assert "survey weights" in joined
        assert "research questions" in joined
        assert "future" in joined
        assert "112-150 words" in joined

