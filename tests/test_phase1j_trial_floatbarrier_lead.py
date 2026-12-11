r"""2026-11-17: the host's own \FloatBarrier is leading structure, like \maketitle.

The assembler writes \FloatBarrier after every section's body, so the span of
the first sentence of a later section begins with it (unless the section
before ends in a float, which then stands in front of the sentence as well). _prose_span trimmed
headings and \maketitle but not this command; the heading behind it then
counted as structure inside the span and the sentence was deferred. In dev
round 105 psy_hsls_matheff_invariance kept the key of a dropped reference in
the first sentence of its literature section ("Deferred citation fix in a
structured context") and was blocked for an unresolved citation.
"""
from src.citations import reconcile_citations

BIB = (
    "@article{goodkey,\n"
    "  author = {Author, A.},\n"
    "  title = {A good paper},\n"
    "  journal = {Journal},\n"
    "  year = {2020},\n"
    "}\n"
)
POOL = [{"paperId": "goodkey"}]
FIRST = (
    "Educational data mining and learning analytics draw on a wide inventory of student-level measures "
    "\\parencite{arxiv_2402.07956}. "
)


def _paper(between: str) -> str:
    return (
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\section{Introduction}\n"
        "The introduction ends with a sentence that cites one pool work \\parencite{goodkey}.\n\n"
        + between +
        "\\section{Prior Literature}\n"
        "\\subsection{Mathematics Self-Efficacy and Utility Value}\n\n"
        + FIRST +
        "Motivation and self-belief measures enter the field in several roles \\parencite{goodkey}.\n\n"
        "\\end{document}\n"
    )


def _reconcile(tex: str):
    logs: list[str] = []
    out, _bib, stats = reconcile_citations(tex, BIB, POOL, log=logs.append)
    return out, stats, logs


def test_the_first_sentence_of_a_section_after_floatbarrier_can_go():
    out, stats, logs = _reconcile(_paper("\\FloatBarrier\n\n"))
    assert stats["sentences_deferred"] == 0
    assert stats["sentences_deleted"] == 1
    assert "arxiv_2402.07956" not in out
    assert "Educational data mining and learning analytics draw" not in out
    assert not any("Deferred citation fix" in line for line in logs)
    # The structure around the deleted sentence is what it was.
    assert "\\FloatBarrier\n\n\\section{Prior Literature}\n\\subsection{Mathematics Self-Efficacy and Utility Value}" in out
    assert "Motivation and self-belief measures enter the field in several roles \\parencite{goodkey}." in out
    assert "The introduction ends with a sentence that cites one pool work \\parencite{goodkey}." in out


def test_it_is_the_same_result_as_without_the_command():
    with_command, stats_with, _ = _reconcile(_paper("\\FloatBarrier\n\n"))
    without, stats_without, _ = _reconcile(_paper(""))
    assert stats_with == stats_without
    assert with_command.replace("\\FloatBarrier\n\n", "") == without


FLOAT = (
    "\\begin{figure}[t]\n"
    "\\centering\n"
    "\\includegraphics[width=\\linewidth]{fig1.pdf}\n"
    "\\caption{A figure that closes the introduction.}\n"
    "\\label{fig:one}\n"
    "\\end{figure}\n\n"
)


def test_a_float_that_closes_the_section_before_still_defers_the_sentence():
    # Dev round 105, ho_cau_apmath_college has this shape (its Introduction ends with a figure), without a
    # bad citation in that place. Not repaired here: the sentence is deferred, as before, and nothing of
    # the float or the sentence is touched.
    tex = _paper(FLOAT + "\\FloatBarrier\n\n")
    out, stats, _logs = _reconcile(tex)
    assert stats["sentences_deferred"] == 1 and stats["sentences_deleted"] == 0
    assert "arxiv_2402.07956" in out
    assert FLOAT in out


def test_the_other_reader_of_the_span_reaches_such_a_sentence_too():
    # src.finalize._drop_empty_citation_commands deletes a sentence whose narrative citation is empty,
    # through the same span rule; a section's first sentence was out of its reach in the same way.
    from src.finalize import _drop_empty_citation_commands

    tex = (
        "\\begin{document}\n"
        "\\section{Introduction}\n"
        "A first section says something plain.\n\n"
        "\\FloatBarrier\n\n"
        "\\section{Prior Literature}\n\n"
        "\\textcite{} showed that self-efficacy predicts enrollment. A second sentence stays.\n\n"
        "\\end{document}\n"
    )
    out, dropped = _drop_empty_citation_commands(tex)
    assert dropped == 1
    assert "\\textcite{}" not in out and "showed that self-efficacy predicts enrollment" not in out
    assert "A second sentence stays." in out
    assert "\\FloatBarrier\n\n\\section{Prior Literature}" in out


def test_a_citation_inside_a_caption_after_floatbarrier_stays_deferred():
    tex = (
        "\\begin{document}\n"
        "\\section{Introduction}\n"
        "A sentence cites one pool work \\parencite{goodkey}.\n\n"
        "\\FloatBarrier\n\n"
        "\\begin{figure}\n"
        "\\caption{" + FIRST.strip() + "}\n"
        "\\end{figure}\n"
        "\\end{document}\n"
    )
    out, stats, _ = _reconcile(tex)
    assert stats["sentences_deferred"] == 1 and stats["sentences_deleted"] == 0
    assert "arxiv_2402.07956" in out
