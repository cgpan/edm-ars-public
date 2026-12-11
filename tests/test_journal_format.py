"""The journal-format check, on manuscripts that pass and on ones that must not.

The check exists because six Phase 1 papers compiled with the ACM conference
template and every automated reader called them fine. Each test below pins one
thing the requirement names: the class, the absence of ACM elements, APA
references, the journal section set, and the venue's length limits.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.journal_format import check_journal_format, strip_acm_commands
from src.venues import load_venue

GOOD_BIB = r"""
@article{smith2020, title={A study}, author={Smith, J.}, year={2020}}
"""

BODY = r"""
\section{Introduction}
Prior work has asked whether non-cognitive factors predict attainment.
This study asks two research questions that the remainder of the paper
addresses in turn.

RQ1. Do non-cognitive factors add predictive value?
RQ2. Is that value stable across subgroups?

\section{Literature Review}
Prior literature on dropout prediction is large.

\section{Method}
\subsection{Data and sample}
The data come from a national sample of 9th graders; the analytic sample
retains 12,000 students.
\subsection{Measures}
The measures are the mathematics self-efficacy scale and the outcome.
\subsection{Analytic strategy}
The estimation procedure is a logistic regression with cross-validation.
Survey weights were not available in the public file, so the analysis is
unweighted and this is stated as a limitation.
Observations were treated as independent; the survey clustering variable is
suppressed in the public release.

\section{Results}
The model discriminated well.

\section{Discussion}
The implications are practical.
A limitation is the cross-sectional design.
Future work should test the mechanism.

\section{References}
"""

TABLE = r"""
\begin{table}[t]
\caption{Descriptives.}
\begin{tabular}{lr}
\hline
A & 1 \\
\hline
\end{tabular}
\end{table}
"""

FIGURE = r"""
\begin{figure}[t]
\includegraphics[width=3in]{x.png}
\caption{A figure.}
\end{figure}
"""


def _drop(text: str, fragment: str) -> str:
    """Remove a fragment whose source line breaks are not significant."""
    pattern = r"\s+".join(re.escape(word) for word in fragment.split())
    return re.sub(pattern, "", text)


def _manuscript(
    *,
    documentclass: str = r"\documentclass[docmode,nonfrench]{apa7}",
    body: str = BODY,
    abstract: str = "This study asks whether non-cognitive factors predict dropout. "
    "Using national data we estimate a logistic model and find that they do.",
    bib_style: str = r"\bibliographystyle{apa}",
    extra_preamble: str = "",
    extra_body: str = "",
) -> str:
    return "\n".join(
        [
            documentclass,
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            extra_preamble,
            r"\title{A title}",
            r"\authorsnames{EDM-ARS}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            abstract,
            r"\end{abstract}",
            body,
            extra_body,
            bib_style,
            r"\bibliography{references}",
            r"\end{document}",
        ]
    )


@pytest.fixture
def aera():
    return load_venue("AERA_OPEN")


class TestPassingManuscript:
    def test_a_complete_journal_manuscript_passes(self, aera) -> None:
        report = check_journal_format(_manuscript() + TABLE + FIGURE, aera)
        assert report.errors == [], [f.code + ": " + f.message for f in report.errors]
        assert report.metrics["documentclass"] == "apa7"
        assert report.metrics["n_tables"] == 1
        assert report.metrics["n_figures"] == 1

    def test_the_report_is_json_ready(self, aera) -> None:
        payload = check_journal_format(_manuscript() + TABLE + FIGURE, aera).to_dict()
        json.dumps(payload)  # must not raise
        for key in ("passed", "error_codes", "warning_codes", "metrics", "findings"):
            assert key in payload


class TestClass:
    def test_acmart_is_a_wrong_class_error(self, aera) -> None:
        report = check_journal_format(
            _manuscript(documentclass=r"\documentclass[sigconf]{acmart}"), aera
        )
        assert "JF_WRONG_CLASS" in report.codes

    def test_no_class_is_an_error(self, aera) -> None:
        report = check_journal_format(_manuscript(documentclass=""), aera)
        assert "JF_NO_CLASS" in report.codes

    def test_another_required_class_is_accepted(self) -> None:
        from src.venues import parse_profile

        profile = parse_profile(
            {
                "name": "X",
                "style": "journal",
                "template": "t.tex",
                "latex_class": "jedm",
            }
        )
        report = check_journal_format(
            _manuscript(documentclass=r"\documentclass{jedm}"), profile
        )
        assert "JF_WRONG_CLASS" not in report.codes


class TestAcmElements:
    @pytest.mark.parametrize(
        "fragment",
        [
            r"\begin{CCSXML}",
            r"\ccsdesc[500]{Applied computing}",
            r"\setcopyright{none}",
            r"\acmDOI{10.1145/1234}",
            r"\bibliographystyle{ACM-Reference-Format}",
            r"\begin{acks}Thanks.\end{acks}",
            r"\settopmatter{printacmref=false}",
        ],
    )
    def test_each_acm_construct_is_reported(self, aera, fragment: str) -> None:
        report = check_journal_format(_manuscript(extra_body=fragment), aera)
        assert "JF_ACM_ELEMENT" in report.codes or "JF_REFERENCES_NOT_APA" in report.codes

    def test_description_is_reported(self, aera) -> None:
        report = check_journal_format(
            _manuscript(extra_body=r"\Description{A line rising.}"), aera
        )
        assert "JF_ACM_ELEMENT" in report.codes

    def test_two_columns_are_reported(self, aera) -> None:
        report = check_journal_format(
            _manuscript(documentclass=r"\documentclass[sigconf]{apa7}"), aera
        )
        assert "JF_TWO_COLUMN" in report.codes

    def test_a_comment_about_acmart_is_not_an_acm_element(self, aera) -> None:
        report = check_journal_format(
            _manuscript(extra_body="% acmart uses \\setcopyright{none} here"), aera
        )
        assert "JF_ACM_ELEMENT" not in report.codes


class TestReferences:
    def test_a_non_apa_bibliography_style_is_an_error(self, aera) -> None:
        report = check_journal_format(
            _manuscript(bib_style=r"\bibliographystyle{ieeetr}"), aera
        )
        assert "JF_REFERENCES_NOT_APA" in report.codes

    def test_apa_styles_are_accepted(self, aera) -> None:
        for style in ("apa", "apalike"):
            report = check_journal_format(_manuscript(bib_style=rf"\bibliographystyle{{{style}}}"), aera)
            assert "JF_REFERENCES_NOT_APA" not in report.codes

    def test_thebibliography_entries_are_checked(self, aera) -> None:
        body = BODY.replace(r"\section{References}", "")
        tex = _manuscript(
            body=body,
            bib_style="",
        ).replace(
            r"\end{document}",
            r"\begin{thebibliography}{9}\bibitem{smith2020} Smith, J. (2020). A study. "
            r"\end{thebibliography}" + "\n" + r"\end{document}",
        )
        report = check_journal_format(tex, aera)
        assert "JF_REFERENCE_ENTRY_NOT_APA" not in report.codes

    def test_a_yearless_entry_is_flagged(self, aera) -> None:
        body = BODY.replace(r"\section{References}", "")
        tex = _manuscript(body=body, bib_style="").replace(
            r"\end{document}",
            r"\begin{thebibliography}{9}\bibitem{smith} Smith, J. A study without a year "
            r"\end{thebibliography}" + "\n" + r"\end{document}",
        )
        report = check_journal_format(tex, aera)
        assert "JF_REFERENCE_ENTRY_NOT_APA" in report.codes


class TestSections:
    def test_missing_literature_is_an_error(self, aera) -> None:
        tex = _manuscript(body=BODY.replace(r"\section{Literature Review}", ""))
        assert "JF_MISSING_LITERATURE" in check_journal_format(tex, aera).codes

    def test_missing_method_is_an_error(self, aera) -> None:
        body = BODY.split(r"\section{Method}")[0] + r"\section{Results}" + BODY.split(r"\section{Results}")[1]
        assert "JF_MISSING_METHOD" in check_journal_format(_manuscript(body=body), aera).codes

    def test_missing_results_is_an_error(self, aera) -> None:
        body = BODY.replace(r"\section{Results}", "")
        assert "JF_MISSING_RESULTS" in check_journal_format(_manuscript(body=body), aera).codes

    def test_missing_discussion_is_an_error(self, aera) -> None:
        body = BODY.replace(r"\section{Discussion}", "")
        assert "JF_MISSING_DISCUSSION" in check_journal_format(_manuscript(body=body), aera).codes

    def test_missing_abstract_is_an_error(self, aera) -> None:
        tex = _manuscript().replace(r"\begin{abstract}", "").replace(r"\end{abstract}", "")
        assert "JF_MISSING_ABSTRACT" in check_journal_format(tex, aera).codes

    def test_an_introduction_without_research_questions_is_an_error(self, aera) -> None:
        body = _drop(
            _drop(
                _drop(
                    BODY,
                    "This study asks two research questions that the remainder of the paper addresses in turn.",
                ),
                "RQ1. Do non-cognitive factors add predictive value?",
            ),
            "RQ2. Is that value stable across subgroups?",
        )
        report = check_journal_format(_manuscript(body=body), aera)
        assert "JF_INTRO_NO_RESEARCH_QUESTION" in report.codes

    def test_method_without_measures_is_an_error(self, aera) -> None:
        body = _drop(
            _drop(BODY, r"\subsection{Measures}"),
            "The measures are the mathematics self-efficacy scale and the outcome.",
        )
        assert "JF_METHOD_NO_MEASURES" in check_journal_format(_manuscript(body=body), aera).codes

    def test_method_without_weights_or_clustering_is_an_error(self, aera) -> None:
        body = _drop(
            _drop(
                BODY,
                "Survey weights were not available in the public file, so the analysis is unweighted and this is stated as a limitation.",
            ),
            "Observations were treated as independent; the survey clustering variable is suppressed in the public release.",
        )
        report = check_journal_format(_manuscript(body=body), aera)
        assert "JF_METHOD_NO_WEIGHTS" in report.codes
        assert "JF_METHOD_NO_CLUSTERING" in report.codes

    def test_no_figures_is_a_warning_not_an_error(self, aera) -> None:
        report = check_journal_format(_manuscript() + TABLE, aera)
        assert "JF_NO_FIGURES" in report.codes
        assert report.passed is True


class TestLimits:
    def test_the_venue_limits_come_from_the_profile(self, aera) -> None:
        assert aera.body_words_max == 12000
        assert aera.abstract_words_max == 150
        assert aera.guidelines_url.startswith("https://")
        assert aera.guidelines_retrieved_at == "2026-11-01"
        assert aera.limits_verified is True

    def test_an_over_long_abstract_is_an_error(self, aera) -> None:
        report = check_journal_format(
            _manuscript(abstract="word " * 200), aera
        )
        assert "JF_ABSTRACT_OVER_LIMIT" in report.codes

    def test_an_over_long_body_is_an_error(self, aera) -> None:
        report = check_journal_format(
            _manuscript(body=BODY + ("word " * 13000)), aera
        )
        assert "JF_WORDS_OVER_LIMIT" in report.codes

    def test_unverified_limits_are_reported_as_a_warning(self) -> None:
        from src.venues import parse_profile

        profile = parse_profile(
            {"name": "X", "style": "journal", "template": "t.tex", "length": {}}
        )
        report = check_journal_format(_manuscript(), profile)
        assert "JF_LIMITS_UNVERIFIED" in report.codes
        assert report.passed is True


class TestStripAcmCommands:
    def test_description_becomes_a_comment(self) -> None:
        tex = r"\includegraphics{x}\Description{A line rising.}" + "\n" + r"\caption{C}"
        cleaned, n = strip_acm_commands(tex)
        assert n == 1
        assert r"\Description{" not in cleaned
        assert "A line rising." in cleaned
        assert "%" in cleaned

    def test_a_clean_manuscript_is_untouched(self) -> None:
        tex = r"\includegraphics{x}\caption{C}"
        cleaned, n = strip_acm_commands(tex)
        assert cleaned == tex and n == 0
