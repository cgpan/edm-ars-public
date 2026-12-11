"""Phase 1j WP2: a citation leaves a sentence only with the whole sentence."""
from __future__ import annotations

import re
from pathlib import Path

from src.citations import (
    _parenthetical_only,
    reconcile_citations,
    remove_citations_by_sentence,
)
from src.latex_sentence_checks import lowercase_sentence_starts

ROOT = Path(__file__).resolve().parents[1]
DOC = "\\documentclass{apa7}\n\\begin{document}\n{body}\n\\end{document}\n"


def _doc(body: str) -> str:
    return DOC.replace("{body}", body)


def test_a_narrative_citation_takes_its_whole_sentence_with_it() -> None:
    tex = _doc(
        "Coursework predicts college going. \\textcite{ghost1} show with New York City data that "
        "preparation does not explain the gap. \\textcite{real1} report the same pattern."
    )
    out, record = remove_citations_by_sentence(tex, ["ghost1"], reason="invented key")
    assert "ghost1" not in out
    assert "show with New York City" not in out
    assert "Coursework predicts college going." in out and "\\textcite{real1} report" in out
    assert len(record["deleted"]) == 1 and not record["trimmed"]
    assert lowercase_sentence_starts(out) == []


def test_a_first_author_in_a_narrative_list_takes_the_sentence() -> None:
    tex = _doc("Prior work is mixed. \\textcite{ghost1} and \\textcite{real1} both illustrate the point. End.")
    out, record = remove_citations_by_sentence(tex, ["ghost1"], reason="unsupported")
    assert "both illustrate" not in out
    assert lowercase_sentence_starts(out) == []


def test_a_parenthetical_list_that_keeps_a_source_loses_only_the_key() -> None:
    tex = _doc("Attendance rose \\parencite{real1, ghost1}. The end.")
    out, record = remove_citations_by_sentence(tex, ["ghost1"], reason="invented key")
    assert "\\parencite{real1}" in out and "Attendance rose" in out
    assert record["trimmed"] and not record["deleted"]


def test_a_parenthetical_citation_with_no_other_source_takes_the_sentence() -> None:
    tex = _doc("Attendance rose \\parencite{ghost1}. The end.")
    out, record = remove_citations_by_sentence(tex, ["ghost1"], reason="invented key")
    assert "Attendance rose" not in out and "The end." in out
    assert record["deleted"]


def test_a_rewriter_sentence_replaces_the_original_when_acceptable() -> None:
    tex = _doc("\\textcite{ghost1} show the gap. The end.")

    def rewriter(sentence: str, keys: list[str]) -> str:
        return "Administrative data show the gap \\parencite{real1}."

    out, record = remove_citations_by_sentence(tex, ["ghost1"], reason="unsupported", rewriter=rewriter)
    assert "Administrative data show the gap" in out and "ghost1" not in out
    assert record["rewritten"] and not record["deleted"]


def test_spans_restrict_the_rule_to_the_judged_sentence() -> None:
    first = "\\textcite{ghost1} show the gap."
    tex = _doc(first + " Later, \\textcite{ghost1} report a replication.")
    start = tex.index(first)
    out, record = remove_citations_by_sentence(
        tex, ["ghost1"], reason="unsupported", spans=[(start, start + len(first))]
    )
    assert "show the gap" not in out
    assert "report a replication" in out


def test_parenthetical_only_reads_the_command_kind() -> None:
    tex = "A \\parencite{a, b}. B \\textcite{a, b} show. C \\parencite{a}."
    assert _parenthetical_only(tex, 0, 18, {"b"})
    assert not _parenthetical_only(tex, 19, 40, {"b"})
    assert not _parenthetical_only(tex, 41, len(tex), {"a"})


def test_reconcile_never_leaves_a_verb_without_its_author() -> None:
    papers = [{"paperId": "real1", "title": "T", "authors": [{"name": "A B"}], "year": 2020}]
    from src.citations import build_bibtex

    tex = _doc("Intro. \\textcite{ghost99} found the same in Texas. \\textcite{real1} agree.")
    out_tex, _bib, stats = reconcile_citations(tex, build_bibtex(papers), papers)
    assert "ghost99" not in out_tex
    assert "found the same in Texas" not in out_tex
    assert lowercase_sentence_starts(out_tex) == []
    assert stats["stripped"] == 1


def test_no_production_code_removes_a_citation_token_directly() -> None:
    """The token-level helper is reached only through the WP2 rule.

    _rewrite_cite_commands may be called only inside remove_citations_by_sentence
    (where it shortens a parenthetical list that keeps a source) and inside the
    legacy drop_citation_key, which nothing on the release path calls any more.
    """
    offenders = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        rel = str(path.relative_to(ROOT))
        for name in ("_rewrite_cite_commands(", "drop_citation_key("):
            for match in re.finditer(re.escape(name), text):
                line = text[text.rfind("\n", 0, match.start()) + 1: text.find("\n", match.start())]
                if line.lstrip().startswith(("def ", "#", "from ", "import ")):
                    continue
                callers = re.findall(r"\ndef (\w+)\(", text[: match.start()])
                caller = callers[-1] if callers else "?"
                if name == "_rewrite_cite_commands(" and caller in {"remove_citations_by_sentence", "drop_citation_key"}:
                    continue
                offenders.append(rel + ":" + caller + " " + name)
    assert offenders == []
