"""Round ten (2026-11-09, N11 Part 4): ho_pred's stripped seed_ keys.

Owner-approved with prompt N11 Part 4: in reconcile_citations, before a cited
key is stripped as invented, map it to "seed_" + key when exactly that key is
in the run's pool, and log each mapping. Nothing else in the reconciliation
changes.

No model call, no paid call; synthetic citation text and bib entries.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import citations  # noqa: E402

BIB = (
    "@article{seed_eccles_wigfield2002,\n"
    "  author    = {Eccles, Jacquelynne S.},\n"
    "  title     = {A study},\n"
    "  year      = {2002},\n"
    "}\n"
)
POOL = [
    {"paperId": "seed_eccles_wigfield2002", "year": 2002, "title": "A study"},
    {"paperId": "seed_pajares1996", "year": 1996, "title": "Another study"},
]


def _paper(body: str) -> str:
    return (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        + body
        + "\n\\end{document}\n"
    )


def test_a_stripped_pool_key_without_its_seed_prefix_is_mapped_and_logged() -> None:
    tex = _paper(
        "The expectancy-value model frames the analysis "
        "\\citep{eccles_wigfield2002} and motivates the design."
    )
    logs: list[str] = []
    out, out_bib, stats = citations.reconcile_citations(
        tex, "", POOL, log=logs.append
    )
    assert "seed_eccles_wigfield2002" in out
    assert "eccles_wigfield2002" not in out.replace("seed_eccles_wigfield2002", "")
    assert stats["stripped"] == 0
    assert stats["invented_keys"] == []
    assert stats["seed_mapped"] == {
        "eccles_wigfield2002": "seed_eccles_wigfield2002"
    }
    assert len(logs) == 1
    assert "eccles_wigfield2002" in logs[0] and "seed_eccles_wigfield2002" in logs[0]
    # The mapped key is back-filled from the pool, never fabricated.
    assert "seed_eccles_wigfield2002" in out_bib


def test_a_key_whose_seed_form_is_not_in_the_pool_is_still_stripped() -> None:
    tex = _paper(
        "A first sentence cites the model \\citep{seed_eccles_wigfield2002}. "
        "A claim is made \\citep{invented1999} and is not supported."
    )
    logs: list[str] = []
    out, _out_bib, stats = citations.reconcile_citations(
        tex, "", POOL, log=logs.append
    )
    assert "invented1999" in stats["invented_keys"]
    assert "invented1999" not in out
    assert stats["seed_mapped"] == {}
    assert logs == []


def test_a_key_already_in_the_pool_is_unchanged_and_unmapped() -> None:
    tex = _paper(
        "The expectancy-value model frames the analysis "
        "\\citep{seed_eccles_wigfield2002} and motivates the design."
    )
    out, _out_bib, stats = citations.reconcile_citations(tex, BIB, POOL)
    assert "\\citep{seed_eccles_wigfield2002}" in out
    assert stats["seed_mapped"] == {}
    assert stats["invented_keys"] == []
    assert stats["stripped"] == 0
