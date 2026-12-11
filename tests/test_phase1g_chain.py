"""Phase 1g 2.2/2.3: the transformation fingerprint chain and the diagnosed
compile fallback.

The chain proves that every step's output is the next step's input and that
every accepted edit (style rewrite, registry label, consistency fix) survives
into the released paper.tex and PDF.  The compile fallback removes only the
diagnosed edit; a discarded edit is named and sets transform_not_applied.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src import finalize as finalize_module


def _norm(value: str) -> str:
    return " ".join((value or "").split())


class TestFingerprintChain:
    def _chain(self, tmp_path: Path) -> finalize_module._TransformChain:
        (tmp_path / "paper.tex").write_text("alpha beta", encoding="utf-8")
        return finalize_module._TransformChain(
            str(tmp_path),
            finalize_module._sha256_text("alpha beta"),
        )

    def test_a_clean_chain_keeps_its_fingerprints(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta gamma", encoding="utf-8")
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        final = chain.finalise()
        assert final["broken"] is False, final["why"]
        assert len(final["alive_fingerprints"]) == 1

    def test_an_unrecorded_deletion_breaks_the_chain(self, tmp_path: Path) -> None:
        # Phase 1h section 3 (J22) supersedes this case: a later step that
        # EDITS an earlier fingerprint records which one and the edit it made
        # (the step's own before/after diff is that record). A step that
        # DELETES the paragraph with no replacement edit is still a break --
        # there is no edit to record and the accepted rewrite is gone.
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text(
            "alpha beta gamma\n\nstay here", encoding="utf-8"
        )
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        chain.begin()
        (tmp_path / "paper.tex").write_text("stay here", encoding="utf-8")
        chain.end("later_step", reported_changes=1)
        final = chain.finalise()
        assert final["broken"] is True
        assert "without recording the edit it made" in final["why"]

    def test_an_unrecorded_rewrite_records_the_edit_it_made(
        self, tmp_path: Path
    ) -> None:
        # J22: a rewrite the caller did not annotate is a recorded supersession
        # only when the step's own diff shows the replacement edit. A blanket
        # removal reason alone is not a record (see the test above).
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta gamma", encoding="utf-8")
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta delta", encoding="utf-8")
        chain.end("name_labels", reported_changes=1)
        final = chain.finalise()
        assert final["broken"] is False, final["why"]
        removed = final["steps"][-1]["fingerprints_removed"]
        assert removed and removed[0]["edit"]["replacement"]

    def test_a_recorded_supersession_does_not_break_the_chain(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta gamma", encoding="utf-8")
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha gamma", encoding="utf-8")
        chain.end(
            "name_labels",
            reported_changes=1,
            removal_reason="a registry label replaced a machine token",
        )
        final = chain.finalise()
        assert final["broken"] is False, final["why"]
        removed = final["steps"][-1]["fingerprints_removed"]
        assert removed and removed[0]["reason"]

    def test_a_discarding_fallback_breaks_the_chain(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta gamma", encoding="utf-8")
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha", encoding="utf-8")
        chain.end(
            "compile_fallback",
            reported_changes=1,
            removal_reason="the fallback restored an earlier source",
            break_reason="the fallback discarded accepted edits",
        )
        final = chain.finalise()
        assert final["broken"] is True
        assert "discarded accepted" in final["why"]

    def test_the_final_source_must_contain_every_survivor(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text("alpha beta gamma", encoding="utf-8")
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[{"kind": "style_rewrite", "text": "alpha beta gamma"}],
        )
        # A writer outside the chain removes the fingerprint; the chain notices
        # at finalise even when no recorded step did it.
        (tmp_path / "paper.tex").write_text("alpha", encoding="utf-8")
        final = chain.finalise()
        assert final["broken"] is True

    def test_a_surviving_rewrite_must_be_in_the_released_pdf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain = self._chain(tmp_path)
        chain.begin()
        (tmp_path / "paper.tex").write_text(
            "alpha beta gamma delta epsilon", encoding="utf-8"
        )
        chain.end(
            "style_pass",
            reported_changes=1,
            fingerprints=[
                {"kind": "style_rewrite", "text": "alpha beta gamma delta epsilon"}
            ],
        )
        # Phase 1h section 3 (J23): "landed" compares the rewrite's after-text
        # with its before-text against the released PDF; a page that matches
        # neither cannot settle it, and only evidence that the page still reads
        # as the BEFORE text marks the edit as not landed. That is the shape
        # here: the chain records the before-text and the PDF prints it.
        chain.begin()
        (tmp_path / "paper.tex").write_text(
            "omega sigma tau phi chi", encoding="utf-8"
        )
        chain.end(
            "reader_prose_repairs",
            reported_changes=1,
            fingerprints=[
                {
                    "kind": "style_rewrite",
                    "text": "omega sigma tau phi chi",
                    "before": "alpha beta gamma delta epsilon",
                }
            ],
        )
        (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.7 fake")
        monkeypatch.setattr(
            finalize_module,
            "_extract_pdf_text",
            lambda path: ("alpha beta gamma delta epsilon", 1),
        )
        final = chain.finalise()
        assert final["broken"] is True
        assert "not in the released PDF" in final["why"]


class TestDiagnosedCompileFallback:
    def test_a_leaked_placeholder_token_is_removed_and_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clean_tex = "alpha beta gamma"
        tex = "alpha \u27e6number\u27e7 beta gamma"
        (tmp_path / "paper_writer_stage.tex").write_text(
            clean_tex, encoding="utf-8"
        )
        (tmp_path / "paper.tex").write_text(tex, encoding="utf-8")
        (tmp_path / "paper.log").write_text(
            "! Package inputenc Error: Unicode character \u27e6 (U+27E6)\n"
            "l.1 alpha \u27e6\n",
            encoding="utf-8",
        )
        chain = finalize_module._TransformChain(
            str(tmp_path), finalize_module._sha256_text(tex)
        )
        chain.begin()
        chain.end("style_pass", reported_changes=1)
        fake = type(
            "FakeRepair",
            (),
            {
                "errors_after": 0,
                "clean": True,
                "to_dict": lambda self: {"errors_after": 0, "clean": True},
            },
        )()
        import src.latex_repair as latex_repair

        monkeypatch.setattr(latex_repair, "compile_and_repair", lambda *a, **k: fake)
        record, outcome = finalize_module._diagnose_compile_failure(
            str(tmp_path), chain, {}, lambda message: None
        )
        assert record["applied"] is True
        assert record["blamed_step"] == "style_pass"
        # Phase 1h section 3 (J24): the fallback bisects to the step and the
        # paragraph that introduced the error and reverts only that edit; it
        # no longer removes placeholder tokens wholesale.
        assert record["actions"][0]["kind"] == "reverted_paragraph"
        assert record["actions"][0]["blamed_step"] == "style_pass"
        assert "\u27e6" not in (tmp_path / "paper.tex").read_text(encoding="utf-8")
        # The fallback names the discarded edit and the chain will set the fact.
        assert outcome["clean"] is True

    def test_paragraph_revert_changes_only_the_blamed_paragraph(self) -> None:
        # Phase 1h section 3 (J24): the blamed edit is located by diffing the
        # blamed step's own before/after at paragraph granularity; only that
        # paragraph is reverted (the 1g code reverted by index across two
        # independently split lists).
        before = "keep this paragraph.\n\nsecond paragraph stays.\n\nthird stays."
        after = "keep this paragraph.\n\nsecond paragraph $ broken.\n\nthird stays."
        current = "keep this paragraph.\n\nsecond paragraph $ broken.\n\nthird stays edited."
        edit = finalize_module._paragraph_edit(
            before, after, "second paragraph $ broken"
        )
        assert edit and edit["before_paragraph"] == "second paragraph stays."
        new_text, actions = finalize_module._apply_paragraph_revert(
            current, edit["before_paragraph"], edit["after_paragraph"]
        )
        assert actions
        assert "second paragraph stays" in new_text
        assert "third stays edited" in new_text


class TestMachineTokenLabels:
    """I27: a repair may not make the identifier check quiet by respelling."""

    def test_a_display_id_becomes_its_registered_title(self) -> None:
        from src.name_labels import replace_machine_tokens_in_prose

        tex = (
            "The required love plot, \\texttt{cau\\_fig2\\_love}, could not "
            "be generated for this comparison."
        )
        out, record = replace_machine_tokens_in_prose(
            tex,
            display_titles={
                "cau_fig2_love": "Standardized Mean Differences Before and After Adjustment"
            },
        )
        assert "cau fig2 love" not in out
        assert "could not be generated" not in out or "Standardized Mean Differences" in out
        # Phase 1h J28: the kind name changed when the repair stopped wrapping
        # the substitution in \emph and started using the registered title
        # directly; the invariant (display id -> registered display title, one
        # recorded replacement) is the same one this test pins.
        assert record["by_kind"].get("texttt_display_title") == 1

    def test_a_registered_identifier_becomes_its_registry_label(self) -> None:
        from src.name_labels import replace_machine_tokens_in_prose

        tex = "The outcome, \\texttt{dropout\\_derived}, is binary."
        out, record = replace_machine_tokens_in_prose(tex)
        # Phase 1h J28: registry label, verbatim (case-adjusted), not a respell.
        assert "high school non-completion indicator (derived)" in out.lower()
        assert "dropout derived" not in out.lower()
        assert "\\emph{" not in out
        assert record["by_kind"].get("texttt_registry_label") == 1

    def test_an_unregistered_variable_code_is_removed_not_respelled(self) -> None:
        from src.name_labels import replace_machine_tokens_in_prose

        tex = (
            "The raw variable code x1\\_socioeconomic\\_status\\_composite was "
            "used as the adjustment."
        )
        out, record = replace_machine_tokens_in_prose(tex)
        assert "raw variable code" not in out.lower()
        # Phase 1h J28 replaces the Phase 1g respell ("socioeconomic status
        # composite" was invented words) with removal: the identifier has no
        # registry label, so the repair removes it rather than respelling it.
        assert "socioeconomic status composite" not in out.lower()
        assert "x1" not in out.lower()
        assert "\\_" not in out
        assert record["by_kind"].get("identifier_removed") == 1

    def test_protected_spans_are_untouched(self) -> None:
        from src.name_labels import replace_machine_tokens_in_prose

        key = "\\val{results.sample\\_weight.value}"
        out, _record = replace_machine_tokens_in_prose("The value is " + key + ".")
        assert key in out

