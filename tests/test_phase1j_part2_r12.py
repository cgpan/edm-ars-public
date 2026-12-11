r"""Round twelve Part 2: the two citation-removal defects and the log line.

Round 2's ho_psy_efficacy lost " T" from the sentence after a deleted one
because _delete_prose_span collapsed every run of three or more newlines in
the whole document, which moved the earlier sentences away from the offsets
the last-to-first loop still held; round 2's psy_els kept its first sentence's
three invented keys because _prose_span did not trim \maketitle as leading
structure and deferred the sentence as structure. These tests pin the two
fixes and the Writer's reconciliation log line.
"""
from src.agents.writer import Writer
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


def _reconcile(tex: str):
    logs: list[str] = []
    out, _bib, stats = reconcile_citations(tex, BIB, POOL, log=logs.append)
    return out, stats, logs


def test_newline_collapse_stays_at_the_deletion_junction() -> None:
    """(a) 2-5 newlines after the introduction heading, two deleted sentences.

    Before the fix, the collapse of the run shortened the text above the later
    deletion and the next deletion cut " T" from "The HSLS:09"; with five
    newlines it cut into the subsection heading.
    """
    for n_newlines in (2, 3, 4, 5):
        tex = (
            "\\begin{document}\n"
            "\\section{Introduction and Rationale}"
            + "\n" * n_newlines
            + "\\subsection{A First Subsection}\n"
            "The first sentence names two works "
            "\\parencite{pajares1996, eccles_wigfield2002}. "
            "The HSLS:09 items operationalize it narrowly.\n\n"
            "\\section{A Later Section}\n"
            "A later sentence names a third work "
            "\\parencite{lent_brown_hackett1994}.\n\n"
            "A kept sentence cites one pool work \\parencite{goodkey}.\n"
            "\\end{document}\n"
        )
        out, stats, _logs = _reconcile(tex)
        assert stats["sentences_deleted"] == 2, n_newlines
        assert stats["sentences_deferred"] == 0, n_newlines
        assert stats["stripped"] == 3, n_newlines
        assert "The HSLS:09 items operationalize it narrowly." in out, n_newlines
        assert " he HSLS:09" not in out, n_newlines
        for heading in (
            "\\section{Introduction and Rationale}",
            "\\subsection{A First Subsection}",
            "\\section{A Later Section}",
        ):
            assert heading in out, (n_newlines, heading)
        for key in ("pajares1996", "eccles_wigfield2002", "lent_brown_hackett1994"):
            assert key not in out, (n_newlines, key)


def test_maketitle_is_trimmed_so_the_first_sentence_can_go() -> None:
    """(b) the paper's first sentence cites three removed keys: delete it."""
    tex = (
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\section{Introduction and Rationale}\n"
        "Mathematics self-efficacy is a domain-specific belief in one's "
        "capability to perform mathematics tasks "
        "\\parencite{pajares1996, eccles_wigfield2002, lent_brown_hackett1994}. "
        "A later sentence cites one pool work \\parencite{goodkey}.\n\n"
        "\\end{document}\n"
    )
    out, stats, _logs = _reconcile(tex)
    assert stats["sentences_deleted"] == 1
    assert stats["sentences_deferred"] == 0
    assert stats["stripped"] == 3
    assert "Mathematics self-efficacy is a domain-specific belief" not in out
    for key in ("pajares1996", "eccles_wigfield2002", "lent_brown_hackett1994"):
        assert key not in out
    assert "\\parencite{goodkey}" in out


def test_a_citation_inside_a_caption_stays_deferred() -> None:
    r"""(c) the same sentence inside \caption{...} is still deferred."""
    tex = (
        "\\begin{document}\n"
        "\\section{Introduction and Rationale}\n"
        "\\begin{figure}\n"
        "\\caption{Mathematics self-efficacy is a domain-specific belief in "
        "one's capability to perform mathematics tasks "
        "\\parencite{pajares1996, eccles_wigfield2002, lent_brown_hackett1994}.}\n"
        "\\end{figure}\n"
        "A later sentence cites one pool work \\parencite{goodkey}.\n\n"
        "\\end{document}\n"
    )
    out, stats, _logs = _reconcile(tex)
    assert stats["sentences_deleted"] == 0
    assert stats["sentences_deferred"] == 1
    assert stats["stripped"] == 0
    for key in ("pajares1996", "eccles_wigfield2002", "lent_brown_hackett1994"):
        assert key in out


def test_the_writer_reconciliation_log_line_names_each_count() -> None:
    """(d) the log line's counts on (b): keys, removed, deleted, deferred."""
    tex = (
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\section{Introduction and Rationale}\n"
        "Mathematics self-efficacy is a domain-specific belief in one's "
        "capability to perform mathematics tasks "
        "\\parencite{pajares1996, eccles_wigfield2002, lent_brown_hackett1994}. "
        "A later sentence cites one pool work \\parencite{goodkey}.\n\n"
        "\\end{document}\n"
    )
    _out, stats, _logs = _reconcile(tex)
    message = Writer._bib_reconciliation_message(stats)
    assert "invented keys found 3" in message
    assert "eccles_wigfield2002" in message
    assert "lent_brown_hackett1994" in message
    assert "pajares1996" in message
    assert "citations removed 3" in message
    assert "sentences deleted 1" in message
    assert "sentences deferred 0" in message
