"""LaTeX hygiene: escaping, log parsing, the repair loop (Phase 1b §3).

Every case here comes from an archived Phase 1 manuscript: F1SCH_ID in text
(6 x "Missing $ inserted"), an & in a bibliography field ("Misplaced alignment
tab character &"), a '#' inside a macro definition, and a variable name in a
label that must NOT be escaped.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src.latex_repair import (
    apply_deterministic_fixes,
    compile_and_repair,
    escape_specials,
    parse_log_errors,
    sanitize_bib,
)


class TestEscape:
    def test_a_variable_name_in_text_is_escaped(self) -> None:
        out, report = escape_specials("the school id F1SCH_ID was available")
        assert "F1SCH\\_ID" in out
        assert report.total == 1

    def test_a_variable_name_inside_texttt_is_escaped(self) -> None:
        out, _ = escape_specials(r"we used \texttt{F1SCH_ID} here")
        assert r"\texttt{F1SCH\_ID}" in out

    def test_math_is_left_alone(self) -> None:
        source = r"$X_{i} = \beta_{0}$"
        out, report = escape_specials(source)
        assert out == source
        assert report.total == 0

    def test_a_label_argument_is_left_alone(self) -> None:
        source = r"\label{fig:model_fit} and \ref{fig:model_fit}"
        out, report = escape_specials(source)
        assert out == source
        assert report.total == 0

    def test_macro_parameter_tokens_are_left_alone(self) -> None:
        source = r"\newcommand{\foo}[2]{#1 and #2}"
        out, report = escape_specials(source)
        assert out == source
        assert report.total == 0

    def test_a_comment_is_not_escaped(self) -> None:
        source = "% 50% of the sample_id\nText_here"
        out, _ = escape_specials(source)
        assert out.splitlines()[0] == "% 50% of the sample_id"
        assert "Text\\_here" in out

    def test_an_already_escaped_character_is_not_doubled(self) -> None:
        out, report = escape_specials(r"price \& value")
        assert out == r"price \& value"
        assert report.total == 0

    def test_begin_and_end_keep_their_environment(self) -> None:
        source = "\\begin{document}\n\\maketitle\n\\begin{quote}\nx\n\\end{quote}\n\\end{document}"
        out, _ = escape_specials(source)
        assert out == source

    def test_a_tabular_ampersand_is_a_separator(self) -> None:
        source = "\\begin{tabular}{ll} a & b \\\\ c & d \\end{tabular}"
        out, report = escape_specials(source)
        assert out == source
        assert report.total == 0

    def test_a_verbatim_environment_is_untouched(self) -> None:
        source = "\\begin{verbatim}\na_1 & b_2\n\\end{verbatim}"
        out, report = escape_specials(source)
        assert out == source
        assert report.total == 0


class TestBib:
    def test_an_ampersand_in_a_title_is_escaped(self) -> None:
        out, count = sanitize_bib("@article{k, title = {Smith & Jones}, year = {2020}}")
        assert r"Smith \& Jones" in out
        assert count == 1

    def test_field_names_and_keys_are_untouched(self) -> None:
        out, _ = sanitize_bib("@article{key_a, title = {A}, year = {2020}}")
        assert "@article{key_a" in out

    def test_nested_braces_are_handled(self) -> None:
        out, _ = sanitize_bib("@article{k, title = {The {DNA} of X & Y}}")
        assert "{The {DNA} of X \\& Y}" in out


class TestLogParsing:
    def test_an_error_line_and_its_source_line_are_parsed(self) -> None:
        log = (
            "(./paper.tex\n"
            "! Missing $ inserted.\n"
            "<inserted text> \n"
            "                $\n"
            "l.233 ... the school F1SCH_ID\n"
            ")\n"
        )
        errors = parse_log_errors(log)
        assert len(errors) == 1
        assert errors[0]["message"] == "Missing $ inserted."
        assert errors[0]["line"] == 233

    def test_a_clean_log_has_no_errors(self) -> None:
        assert parse_log_errors("Output written on paper.pdf (12 pages).") == []


class TestDeterministicFix:
    def test_missing_dollar_escapes_the_underscore_it_names(self) -> None:
        tex = "one\nthe id F1SCH_ID here\nthree"
        errors = [{"message": "Missing $ inserted.", "line": 2, "context": ""}]
        fixed, applied = apply_deterministic_fixes(tex, errors)
        assert "F1SCH\\_ID" in fixed
        assert len(applied) == 1

    def test_a_line_that_needs_nothing_is_left_alone(self) -> None:
        tex = "one\ntwo\nthree"
        errors = [{"message": "Missing $ inserted.", "line": 2, "context": ""}]
        _fixed, applied = apply_deterministic_fixes(tex, errors)
        assert applied == []

    def test_an_unknown_message_is_left_for_the_model(self) -> None:
        tex = "a_b"
        errors = [{"message": "Undefined control sequence.", "line": 1, "context": ""}]
        _fixed, applied = apply_deterministic_fixes(tex, errors)
        assert applied == []


class TestRepairLoop:
    def test_the_escape_pass_alone_makes_a_broken_document_compile(self, tmp_path: Path) -> None:
        """A compiler that fails while an unescaped _ remains, and only then."""

        def compile_fn(out_dir: str, tex_file: str) -> dict:
            text = (tmp_path / "paper.tex").read_text()
            log = tmp_path / "paper.log"
            if "F1SCH_ID" in text.replace("\\_", "_" * 0):
                if "F1SCH\\_ID" not in text:
                    log.write_text(
                        "! Missing $ inserted.\n<inserted text>\n                $\n"
                        "l.3 ... F1SCH_ID here\n"
                    )
                    return {"success": False, "steps": []}
            log.write_text("Output written on paper.pdf (2 pages).\n")
            return {"success": True, "steps": []}

        (tmp_path / "paper.tex").write_text("one\ntwo\nF1SCH_ID here\nfour")
        result = compile_and_repair(str(tmp_path), compile_fn=compile_fn, max_rounds=3)
        assert result.escapes >= 1
        assert result.errors_after == 0
        assert result.clean is True
        assert "F1SCH\\_ID" in (tmp_path / "paper.tex").read_text()
        assert (tmp_path / "paper.tex.orig-latex").exists()

    def test_a_model_repair_is_used_once_when_the_escaper_cannot_help(
        self, tmp_path: Path
    ) -> None:
        calls = {"n": 0}

        def compile_fn(out_dir: str, tex_file: str) -> dict:
            log = tmp_path / "paper.log"
            text = (tmp_path / "paper.tex").read_text()
            if "FIXED" in text:
                log.write_text("Output written on paper.pdf (1 page).\n")
                return {"success": True, "steps": []}
            log.write_text("! Undefined control sequence.\nl.1 \\nosuchmacro\n")
            return {"success": False, "steps": []}

        def model_fixer(errors, tex):
            calls["n"] += 1
            return tex.replace("\\nosuchmacro", "FIXED")

        (tmp_path / "paper.tex").write_text("\\nosuchmacro")
        result = compile_and_repair(
            str(tmp_path),
            compile_fn=compile_fn,
            model_fixer=model_fixer,
            max_rounds=3,
        )
        assert calls["n"] == 1
        assert result.model_repairs == 1
        assert result.errors_after == 0

    def test_unrepairable_errors_are_reported_not_hidden(self, tmp_path: Path) -> None:
        def compile_fn(out_dir: str, tex_file: str) -> dict:
            (tmp_path / "paper.log").write_text(
                "! Undefined control sequence.\nl.1 \\nosuchmacro\n"
            )
            return {"success": False, "steps": []}

        (tmp_path / "paper.tex").write_text("\\nosuchmacro")
        result = compile_and_repair(str(tmp_path), compile_fn=compile_fn)
        assert result.errors_after == 1
        assert result.clean is False


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not on PATH")
class TestRealCompile:
    def test_a_variable_name_stops_breaking_the_document(self, tmp_path: Path) -> None:
        body = (
            r"\documentclass{article}" + "\n"
            r"\begin{document}" + "\n"
            r"The school identifier F1SCH_ID is available." + "\n"
            r"\end{document}"
        )
        (tmp_path / "paper.tex").write_text(body)
        result = compile_and_repair(
            str(tmp_path),
            compile_fn=lambda d, f: subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", f],
                cwd=d,
                capture_output=True,
                timeout=120,
            ),
        )
        assert result.errors_after == 0
        assert (tmp_path / "paper.pdf").exists()
