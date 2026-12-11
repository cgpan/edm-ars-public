"""Phase 1e assembler tests (Lead-owned)."""
from __future__ import annotations

import json
import os

from src.assembler import (
    apa_title_case,
    assemble_manuscript,
    build_figure_float,
    extract_float_environments,
    reassemble_paper,
    running_head,
    split_paper_tex,
)

TEMPLATE = """\\documentclass[man,floatsintext]{apa7}
\\title{%%PLACEHOLDER:TITLE%%}
\\shorttitle{%%PLACEHOLDER:SHORTTITLE%%}
\\authorsnames{%%PLACEHOLDER:AUTHORS%%}
\\abstract{%%PLACEHOLDER:ABSTRACT%%}
\\keywords{%%PLACEHOLDER:KEYWORDS%%}
\\input{numbers}
\\begin{document}
\\maketitle
%%PLACEHOLDER:PAPER_BODY%%
\\printbibliography
\\end{document}
"""


def _results_with_figure(tmp_path, figure_id="fig_forest", title="Causal estimates by estimator", n=1278):
    (tmp_path / (figure_id + ".pdf")).write_bytes(b"%PDF-1.4 fake")
    return {
        "figures_metadata": [
            {
                "id": figure_id,
                "file": figure_id + ".pdf",
                "title": "Causal estimates by estimator",
                "model": "Matching estimator",
                "estimand": "ATT",
                "sample": "held-out test partition",
                "n": n,
                "recorded": True,
                "binning": {"scheme": "none", "n_bins": None},
                "values": [{"estimate": 0.003}],
            }
        ]
    }


def _front(title="A causal estimate of math self-efficacy on college attendance"):
    return (
        "\\title{" + title + "}\n"
        "\\begin{abstract}Question. Data and sample. Design. Estimate. Scope.\\end{abstract}\n"
        "\\keywords{self-efficacy, college, causal}"
    )


def test_running_head_whole_words_at_most_50():
    head = running_head("No detectable targeting benefit: an individual-level analysis of math self-efficacy")
    assert len(head) <= 50
    assert not head.endswith("...")
    # Section 4.6: a cut prefix of a long title is rejected; the genuine
    # short title is the subtitle after the colon.
    assert head == "an individual-level analysis of math self-efficacy"


def test_running_head_never_cuts_a_word():
    head = running_head("Extraordinarilylongsinglewordthatexceedsthefiftycharacterlimit entirely")
    assert head == "Automated Research"


def test_apa_title_case_small_words_and_compounds():
    assert apa_title_case("the role of self-efficacy: evidence from HSLS") == (
        "The Role of Self-Efficacy: Evidence From HSLS"
    )


def test_figure_float_has_italic_caption_and_note():
    entry = {
        "kind": "figure",
        "id": "fig_forest",
        "graphic": "fig_forest.pdf",
        "title": "Causal estimates by estimator",
        "note": "Model: Matching estimator. Sample: held-out test partition, n = 1,278.",
    }
    tex = build_figure_float(entry)
    assert "\\begin{figure}[t]" in tex
    assert "width=6.5in,height=7in,keepaspectratio" in tex
    assert "\\caption{\\textit{Causal Estimates by Estimator}}" in tex
    assert "Note." in tex


def test_extract_model_typed_float_is_removed_and_reported():
    body = "Text mentions Figure~\\ref{fig:forest} here.\n\n" + (
        "\\begin{figure}[h]\n\\includegraphics[width=\\columnwidth]{forest.png}\n"
        "\\caption{Stub.}\n\\label{fig:forest}\n\\end{figure}\n"
    )
    cleaned, extracted = extract_float_environments(body)
    assert "begin{figure}" not in cleaned
    assert extracted and extracted[0]["id"] == "forest"


def test_assemble_places_placeholder_after_first_mention(tmp_path):
    results = _results_with_figure(tmp_path)
    sections = [
        {
            "name": "Results",
            "body": (
                "\\section{Results}\n\n"
                "The estimate is shown in Figure~\\ref{fig:forest}.\n\n"
                "A second paragraph follows.\n\n[[FIGURE:fig_forest]]"
            ),
        }
    ]
    tex, report = assemble_manuscript(
        template=TEMPLATE,
        front=_front(),
        sections=sections,
        results=results,
        output_dir=str(tmp_path),
    )
    assert "[[FIGURE:fig_forest]]" not in tex
    assert "\\caption{\\textit{Causal Estimates by Estimator}}" in tex
    assert tex.index("begin{figure}") > tex.index("The estimate is shown")
    assert "\\FloatBarrier" in tex
    assert report["placement"]["placed"] == ["fig_forest"]
    assert report["n_figures"] == 1
    assert "%%PLACEHOLDER:" not in tex
    assert "\\shorttitle{" in tex


def test_assemble_places_display_without_placeholder_after_mention(tmp_path):
    results = _results_with_figure(tmp_path)
    sections = [{"name": "Results", "body": "See Figure~\\ref{fig:forest}.\n\nNext paragraph."}]
    tex, report = assemble_manuscript(
        template=TEMPLATE, front=_front(), sections=sections,
        results=results, output_dir=str(tmp_path),
        required_displays=["fig_forest"],
    )
    assert "begin{figure}" in tex
    assert report["placement"]["placed"] == ["fig_forest"]


def test_required_uncited_display_is_placed_with_a_deterministic_citation(tmp_path):
    results = _results_with_figure(tmp_path)
    sections = [{"name": "Results", "body": "No display is mentioned here."}]
    tex, report = assemble_manuscript(
        template=TEMPLATE, front=_front(), sections=sections,
        results=results, output_dir=str(tmp_path),
        required_displays=["fig_forest"],
    )
    assert "begin{figure}" in tex
    # Every display must be cited (section 3.1): a deterministic citation
    # sentence is inserted with the float, so it is not uncited.
    assert (
        "Figure~\\ref{fig:fig_forest} shows effect estimates with "
        "confidence intervals by estimator." in tex
    )
    assert report["placement"]["uncited"] == []
    assert report["placement"]["fallback_cited"] == ["fig_forest"]


def test_table_full_float_is_reduced_to_tabular(tmp_path):
    (tmp_path / "tables").mkdir()
    with open(tmp_path / "tables" / "model_comparison.tex", "w", encoding="utf-8") as fh:
        fh.write(
            "\\begin{table}[htbp]\n\\caption{Model comparison.}\n\\label{tab:model_comparison}\n"
            "\\begin{tabular}{lrr}\n\\toprule\nA & B & C \\\\\n\\midrule\n"
            "1 & 2 & 3 \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
    results = {"figures_metadata": []}
    sections = [{"name": "Results", "body": "Table~\\ref{tab:model_comparison} reports the models.\n\n[[TABLE:tab_model_comparison]]"}]
    tex, _report = assemble_manuscript(
        template=TEMPLATE, front=_front(), sections=sections,
        results=results, output_dir=str(tmp_path),
    )
    assert tex.count("\\begin{table}") == 1
    assert "\\toprule" in tex
    assert "\\caption{\\textit{Model Comparison}}" in tex


def test_short_title_is_whole_words_and_no_ellipsis(tmp_path):
    results = {"figures_metadata": []}
    title = "No detectable targeting benefit: an individual-level analysis of math self-efficacy"
    tex, report = assemble_manuscript(
        template=TEMPLATE, front=_front(title), sections=[{"name": "Intro", "body": "Text."}],
        results=results, output_dir=str(tmp_path),
    )
    assert len(report["short_title"]) <= 50
    assert "..." not in report["short_title"]
    assert report["short_title"] in tex


def test_reassemble_paper_parses_sections_and_floats(tmp_path):
    results = _results_with_figure(tmp_path)
    paper_tex = TEMPLATE.replace(
        "%%PLACEHOLDER:PAPER_BODY%%",
        "\\section{Results}\n\nSee Figure~\\ref{fig:forest}.\n\n"
        "\\begin{figure}[h]\n\\includegraphics[width=\\columnwidth]{fig_forest.png}\n"
        "\\caption{Stub caption.}\n\\label{fig:forest}\n\\end{figure}",
    ).replace("%%PLACEHOLDER:TITLE%%", "Title").replace("%%PLACEHOLDER:ABSTRACT%%", "Abstract text")
    tex, report = reassemble_paper(
        template=TEMPLATE, paper_tex=paper_tex, results=results,
        output_dir=str(tmp_path), required_displays=["fig_forest"],
    )
    assert "\\section{Results}" in tex
    assert "Causal Estimates by Estimator" in tex
    assert "Stub caption" not in tex
    assert report["placement"]["placed"] == ["fig_forest"]

def test_assembler_consumes_finalize_sidecar_list(tmp_path):
    """finalize passes results['figure_sidecars'], not figures_metadata.

    This is the production path: the fallback generator and the PDF checks read
    the sidecars on disk, so a figure present there must be placeable even when
    results.json itself has no figures_metadata entry.
    """
    results = _results_with_figure(tmp_path)
    sidecars = results["figures_metadata"]
    results = {"figure_sidecars": sidecars}
    sections = [
        {
            "name": "Results",
            "body": (
                "\\section{Results}\n\n"
                "Figure~\\ref{fig:forest} shows the estimates.\n\n"
                "[[FIGURE:fig_forest]]"
            ),
        }
    ]
    tex, report = assemble_manuscript(
        template=TEMPLATE, front=_front(), sections=sections,
        results=results, output_dir=str(tmp_path),
        required_displays=["fig_forest"],
    )
    assert "\\begin{figure}" in tex
    assert report["placement"]["placed"] == ["fig_forest"]
    assert report["n_figures"] == 1