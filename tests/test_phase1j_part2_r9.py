"""Round nine (2026-11-09, N10 Part 2): the citation drop counted per
(sentence, key) pair.

Synthetic run directories with a fake judge; no model call, no paid call. The
old count was per key: a key the judge marked in two sentences counted as
dropped when one of its drops applied, even when the other sentence still cited
it. The new report lists every key with a failed pair, and unsupported_remaining
counts the failed pairs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import citation_fidelity  # noqa: E402
from src.citation_fidelity import (  # noqa: E402
    _normalized_sentence,
    apply_citation_drops,
    citation_fidelity_findings,
    run_citation_fidelity,
)

BLOCKING = (
    "citation_fidelity_judge_unavailable",
    "citation_fidelity_unjudged_excessive",
    "citation_drop_not_applied",
)


def _literature(*keys: str) -> str:
    return json.dumps({
        "papers": [
            {
                "paperId": key,
                "title": "Work " + key,
                "abstract": "An abstract for " + key + ".",
                "authors": ["A. Author"],
                "year": 2020,
            }
            for key in keys
        ]
    })


def _supported(_prompt: str) -> str:
    return json.dumps({"label": "supported", "reason": "the abstract says so"})


def _unsupported(_prompt: str) -> str:
    return json.dumps({"label": "unsupported", "reason": "the abstract contradicts it"})


def _findings(run: Path) -> dict[str, dict]:
    return {
        str(item.get("code")): item
        for item in citation_fidelity_findings(run)
    }


def _run_dir(tmp_path: Path, paper: str, *keys: str) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "paper.tex").write_text(paper, encoding="utf-8")
    (run / "references.bib").write_text("", encoding="utf-8")
    (run / "literature_context.json").write_text(_literature(*keys), encoding="utf-8")
    return run


def test_a_key_marked_in_two_sentences_with_a_deferred_caption_still_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One drop applies (a parenthetical trim), the caption's is deferred: blocks."""
    monkeypatch.setattr(citation_fidelity, "_contract_rewrite", lambda *a, **k: None)
    run = _run_dir(
        tmp_path,
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        "The removable claim cites two works \\parencite{key_a,key_b} in one list.\n"
        "\\begin{figure}\n"
        "\\caption{A caption cites \\parencite{key_b} inside a braced structure.}\n"
        "\\end{figure}\n"
        "\\end{document}\n",
        "key_a", "key_b",
    )

    def judge(prompt: str) -> str:
        # key_b is unsupported in both sentences; key_a is supported.
        if "Work key_b" in prompt:
            return _unsupported(prompt)
        return _supported(prompt)

    report = run_citation_fidelity(str(run), None, None, llm=judge)
    # The key dropped in the removable sentence and failed in the caption: it is
    # reported in both lists, and its failed pair blocks.
    assert "key_b" in report["dropped_keys"]
    assert report["drop_not_applied"] == ["key_b"]
    assert report["n_drop_not_applied"] == 1
    assert report["n_failed_drops"] == 1
    assert report["failed_drops"][0]["key"] == "key_b"
    assert report["unsupported_remaining"] == 1
    assert report["pass"] is False
    assert _findings(run)["citation_drop_not_applied"]["fail_closed"] is True
    # The caption is left as it is (deferred), so the citation is still there.
    paper = (run / "paper.tex").read_text(encoding="utf-8")
    assert "A caption cites" in paper and "\\parencite{key_b}" in paper


def test_two_unsupported_keys_in_one_parenthetical_list_both_leave_and_neither_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(citation_fidelity, "_contract_rewrite", lambda *a, **k: None)
    run = _run_dir(
        tmp_path,
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        "The claim cites three works \\parencite{key_a,key_b,key_ok} in one list.\n"
        "\\end{document}\n",
        "key_a", "key_b", "key_ok",
    )

    def judge(prompt: str) -> str:
        if "Work key_ok" in prompt:
            return _supported(prompt)
        return _unsupported(prompt)

    report = run_citation_fidelity(str(run), None, None, llm=judge)
    assert report["n_drop_not_applied"] == 0
    assert report["drop_not_applied"] == []
    assert report["failed_drops"] == []
    assert report["unsupported_remaining"] == 0
    assert report["pass"] is True
    assert set(report["dropped_keys"]) >= {"key_a", "key_b"}
    paper = (run / "paper.tex").read_text(encoding="utf-8")
    assert "\\parencite{key_ok}" in paper
    codes = set(_findings(run))
    assert not (codes & set(BLOCKING))


def test_a_key_cited_in_a_supported_third_sentence_stays_cited_and_does_not_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(citation_fidelity, "_contract_rewrite", lambda *a, **k: None)
    run = _run_dir(
        tmp_path,
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        "The first claim cites one work \\parencite{key_b} and the judge rejects it.\n"
        "The second claim cites one work \\parencite{key_b} and the judge supports it here.\n"
        "\\end{document}\n",
        "key_b",
    )

    def judge(prompt: str) -> str:
        if "first claim" in prompt:
            return _unsupported(prompt)
        return _supported(prompt)

    report = run_citation_fidelity(str(run), None, None, llm=judge)
    assert report["n_drop_not_applied"] == 0
    assert report["drop_not_applied"] == []
    assert report["failed_drops"] == []
    assert report["unsupported_remaining"] == 0
    assert report["pass"] is True
    paper = (run / "paper.tex").read_text(encoding="utf-8")
    # The first sentence is gone; the supported sentence keeps its citation.
    assert "The first claim" not in paper
    assert "\\parencite{key_b}" in paper
    codes = set(_findings(run))
    assert not (codes & set(BLOCKING))


def test_apply_citation_drops_returns_the_failed_pairs() -> None:
    tex = "Only one sentence cites \\parencite{key_a,key_b} here.\n"
    normalized = _normalized_sentence(tex)
    applied, _removals, dropped, _groups, failed = apply_citation_drops(
        tex, [(normalized, "key_a"), (normalized, "key_b")],
    )
    assert failed == []
    assert dropped == ["key_a", "key_b"]
    assert "key_a" not in applied and "key_b" not in applied
    # A sentence the paper does not hold fails every pair it carries.
    _tex, _removals, _dropped, _groups, failed = apply_citation_drops(
        tex, [("a sentence the paper does not hold", "key_z")],
    )
    assert failed == [("a sentence the paper does not hold", "key_z")]
