"""Phase 1c §2.1: integrity regressions and the protected-span contract.

Every test here is a guard the owner asked for after reading a paper whose
PDF contained 113 raw key strings while the build reported "0 LaTeX errors".
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.latex_repair import (
    apply_deterministic_fixes,
    compile_and_repair,
    parse_log_unresolved,
    protected_span_texts,
    protected_spans,
)
from src.pdf_integrity import key_prefixes, scan_text
from src.release import (
    SIGNAL_RAW_KEY_IN_PDF,
    SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM,
    SIGNAL_UNRESOLVED_REFERENCE,
    decide_release,
)


class TestPdfScan:
    def test_raw_keys_are_counted_and_deduplicated(self) -> None:
        text = (
            "The ICC was results.icc.icc and the base rate was "
            "data_report.class_balance.class_1 of students.\n"
            "Again results.icc.icc.\n"
        )
        r = scan_text(text)
        assert r.raw_key_occurrences == 3
        assert r.raw_keys == [
            "results.icc.icc",
            "data_report.class_balance.class_1",
        ]
        assert not r.ok

    def test_a_clean_document_passes(self) -> None:
        r = scan_text("The ICC was .07 and the base rate was .04.", log_text="")
        assert r.ok
        assert r.raw_keys == []

    def test_registered_prefix_is_scanned(self) -> None:
        r = scan_text(
            "the value was analysis_output.alpha.x",
            prefixes=key_prefixes(["analysis_output.alpha.x"]),
        )
        assert r.raw_keys == ["analysis_output.alpha.x"]

    def test_placeholder_reference_is_counted(self) -> None:
        r = scan_text("Table ?? reports the primary metric.")
        assert r.placeholder_refs == 1
        assert not r.ok

    def test_unknown_number_key_message_is_counted(self) -> None:
        r = scan_text("! Unknown number key: results.icc.icc")
        assert r.unknown_number_key == ["results.icc.icc"]
        assert not r.ok

    def test_undefined_reference_and_citation_are_errors(self) -> None:
        log = (
            "LaTeX Warning: Reference \x60tab:model_comparison' on page 3 "
            "undefined on input line 120.\n"
            "LaTeX Warning: Citation \x60smith2020' on page 2 undefined on input "
            "line 40.\n"
        )
        r = scan_text("no keys here", log_text=log)
        assert r.undefined_references == ["tab:model_comparison"]
        assert r.undefined_citations == ["smith2020"]
        assert not r.ok

    def test_parse_log_unresolved_matches_the_pdf_scanner(self) -> None:
        log = (
            "LaTeX Warning: Reference \x60tab:x' on page 1 undefined on input "
            "line 2.\n"
        )
        assert parse_log_unresolved(log)["references"] == ["tab:x"]


class TestProtectedSpans:
    def test_all_five_span_kinds_are_found(self) -> None:
        tex = (
            "\\val{data_report.analytic_n} \\ref{tab:x} \\label{tab:x} "
            "\\cite{a,b} \\input{numbers}"
        )
        texts = protected_span_texts(tex)
        assert texts == [
            "\\val{data_report.analytic_n}",
            "\\ref{tab:x}",
            "\\label{tab:x}",
            "\\cite{a,b}",
            "\\input{numbers}",
        ]

    def test_optional_cite_arguments_are_one_span(self) -> None:
        spans = protected_spans("see \\cite[see][p.~3]{a,b} now")
        assert len(spans) == 1
        assert spans[0][2] == "\\cite[see][p.~3]{a,b}"

    def test_deterministic_fix_does_not_escape_inside_a_key(self) -> None:
        tex = "the key \\val{data_report.analytic_n} and a_bare_name"
        errors = [{"message": "Missing $ inserted.", "line": 1, "context": ""}]
        fixed, applied = apply_deterministic_fixes(tex, errors)
        assert "\\val{data_report.analytic_n}" in fixed
        assert "a\\_bare\\_name" in fixed
        assert applied


class TestRepairAcceptance:
    @staticmethod
    def _compiler(tmp_path: Path, error_count):
        def compile_fn(out_dir: str, tex_file: str) -> dict:
            text = (tmp_path / "paper.tex").read_text()
            n = error_count(text)
            if n:
                log = "\n".join(
                    f"! Undefined control sequence.\nl.{i + 1} \\bad" for i in range(n)
                )
                (tmp_path / "paper.log").write_text(log + "\n")
                return {"success": False, "steps": []}
            (tmp_path / "paper.log").write_text(
                "Output written on paper.pdf (1 page).\n"
            )
            return {"success": True, "steps": []}

        return compile_fn

    def test_a_repair_that_increases_errors_is_reverted(self, tmp_path: Path) -> None:
        """The Phase 1b 15 -> 40 case."""
        (tmp_path / "paper.tex").write_text(
            "\\documentclass{article}\n\\begin{document}\n"
            + "\\bad " * 15
            + "\n\\end{document}\n"
        )
        before = (tmp_path / "paper.tex").read_text()

        def fixer(errors, tex):
            return tex.replace("\\bad \\bad", "\\bad " * 40, 1)

        result = compile_and_repair(
            str(tmp_path),
            compile_fn=self._compiler(
                tmp_path, lambda text: text.count("\\bad")
            ),
            model_fixer=fixer,
        )
        assert result.errors_before == 15
        assert result.errors_after == 15
        assert result.model_repair_rejected == 1
        assert (tmp_path / "paper.tex").read_text() == before

    def test_a_repair_that_changes_a_protected_span_is_rejected(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "paper.tex").write_text(
            "\\documentclass{article}\n\\begin{document}\n"
            "The value was \\val{results.auc} today.\n\\nosuchmacro\n"
            "\\end{document}\n"
        )

        def fixer(errors, tex):
            return tex.replace("\\val{results.auc}", "results.auc")

        result = compile_and_repair(
            str(tmp_path),
            compile_fn=self._compiler(tmp_path, lambda text: text.count("\\nosuchmacro")),
            model_fixer=fixer,
        )
        assert result.model_repair_rejected == 1
        assert "\\val{results.auc}" in (tmp_path / "paper.tex").read_text()

    def test_a_repair_that_changes_text_outside_the_failing_line_is_rejected(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "paper.tex").write_text(
            "\\documentclass{article}\n\\begin{document}\n"
            "Unrelated prose that must not change.\n\\nosuchmacro\n"
            "\\end{document}\n"
        )

        def fixer(errors, tex):
            return tex.replace(
                "Unrelated prose that must not change.", "A different sentence."
            ).replace("\\nosuchmacro", "fixed")

        result = compile_and_repair(
            str(tmp_path),
            compile_fn=self._compiler(tmp_path, lambda text: text.count("\\nosuchmacro")),
            model_fixer=fixer,
        )
        assert result.model_repair_rejected == 1
        assert "Unrelated prose that must not change." in (
            tmp_path / "paper.tex"
        ).read_text()

    def test_a_repair_that_strictly_reduces_errors_is_accepted(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "paper.tex").write_text(
            "\\documentclass{article}\n\\begin{document}\n"
            "\\nosuchmacro\n\\otherbad\n\\end{document}\n"
        )

        def compile_fn(out_dir: str, tex_file: str) -> dict:
            text = (tmp_path / "paper.tex").read_text()
            lines = [
                index
                for index, line in enumerate(text.splitlines(), 1)
                if "\\nosuchmacro" in line or "\\otherbad" in line
            ]
            log = "\n".join(
                f"! Undefined control sequence.\nl.{line} \\bad" for line in lines
            )
            (tmp_path / "paper.log").write_text(log + "\n")
            return {"success": not lines, "steps": []}

        def fixer(errors, tex):
            return tex.replace("\\nosuchmacro", "fixed")

        result = compile_and_repair(
            str(tmp_path),
            compile_fn=compile_fn,
            model_fixer=fixer,
        )
        assert result.model_repair_rejected == 0
        assert result.errors_after == 1
        assert result.errors_before == 2


class TestReleaseSignals:
    def test_raw_key_blocks_when_promoted(self) -> None:
        d = decide_release(
            raw_key_in_pdf=3,
            policy={"fail_closed_on": [SIGNAL_RAW_KEY_IN_PDF]},
        )
        assert not d.released
        assert d.status == "blocked"
        assert d.to_dict()["blocked_by"] == [SIGNAL_RAW_KEY_IN_PDF]

    def test_unresolved_reference_blocks_when_promoted(self) -> None:
        d = decide_release(
            unresolved_reference=2,
            policy={"fail_closed_on": [SIGNAL_UNRESOLVED_REFERENCE]},
        )
        assert not d.released

    def test_unknown_primary_claims_block_when_promoted(self) -> None:
        d = decide_release(
            unknown_value_in_primary_claim=1,
            policy={"fail_closed_on": [SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM]},
        )
        assert not d.released


class TestTemplates:
    @pytest.mark.parametrize(
        "name", ["paper_template_journal.tex", "paper_template_v2.tex"]
    )
    def test_numbers_tex_is_input_unconditionally(self, name: str) -> None:
        root = Path(__file__).resolve().parents[1]
        text = (root / "templates" / name).read_text()
        assert "\\input{numbers}" in text
        assert "IfFileExists{numbers" not in text

    def test_jargon_rewrite_never_touches_the_include_argument(self) -> None:
        from src.jargon import rewrite_jargon

        tex = "\\IfFileExists{numbers.tex}{\\input{numbers}}{}\n"
        out, changes = rewrite_jargon(tex)
        assert out == tex
        assert changes == []


class TestKeyValidation:
    def test_unknown_key_sentence_is_deleted_and_recorded(self) -> None:
        from src.key_validation import delete_unknown_sentences

        tex = (
            "The ICC was \\val{results.icc.icc}, which is small. "
            "We find that \\val{results.invented} matters. "
            "A third sentence stays."
        )
        cleaned, deleted = delete_unknown_sentences(tex, ["results.icc.icc"])
        assert "results.invented" not in cleaned
        assert "A third sentence stays." in cleaned
        assert deleted[0]["key"] == "results.invented"

    def test_a_primary_sentence_is_identified(self) -> None:
        from src.key_validation import is_primary

        assert is_primary("The primary estimate is positive.")
        assert is_primary("anything", abstract=True)
        assert not is_primary("The appendix lists the variables.")

    def test_abstract_bare_numeral_is_flagged(self) -> None:
        from src.key_validation import validate_section

        v = validate_section(
            "The model reached AUC = 0.81 in 2016.", ["results.auc"], abstract=True
        )
        assert "0.81" in v.bare_numerals
        assert "2016" not in v.bare_numerals

    def test_abstract_keyed_numeral_passes(self) -> None:
        from src.key_validation import validate_section

        v = validate_section(
            "The model reached \\val{results.auc} in 2016.",
            ["results.auc"],
            abstract=True,
        )
        assert v.bare_numerals == []

    def test_icc_key_without_caveat_is_flagged(self) -> None:
        from src.key_validation import validate_section

        v = validate_section(
            "The ICC was \\val{results.icc.icc}.",
            ["results.icc.icc"],
            icc_keys=["results.icc.icc"],
        )
        assert v.caveat_missing

    def test_icc_key_with_caveat_passes(self) -> None:
        from src.key_validation import validate_section

        v = validate_section(
            "The ICC on the reconstructed, unvalidated clusters was "
            "\\val{results.icc.icc}.",
            ["results.icc.icc"],
            icc_keys=["results.icc.icc"],
        )
        assert not v.caveat_missing


class TestSectionScope:
    def test_methods_get_data_report_not_result_keys(self) -> None:
        from src.agents.writer import Writer
        from src.numbers import NumberEntry

        entries = [
            NumberEntry(
                key="data_report.analytic_n",
                macro="data_report.analytic_n",
                value=100.0,
                rendered="100",
                source="data_report.analytic_n",
                label="analytic n",
                kind="count",
            ),
            NumberEntry(
                key="results.auc",
                macro="results.auc",
                value=0.8,
                rendered=".80",
                source="results.auc",
                label="auc",
                kind="bounded",
            ),
        ]
        methods = Writer._section_key_filter("Methods", entries)
        assert [e.key for e in methods] == ["data_report.analytic_n"]
        results = Writer._section_key_filter("Results", entries)
        assert {e.key for e in results} == {"data_report.analytic_n", "results.auc"}
