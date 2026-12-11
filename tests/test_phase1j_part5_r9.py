"""Round nine (2026-11-09, N10 Part 5): the finalize content-repair step's two
limits - at most 2 rewrite attempts per sentence and at most 60 model calls in
the step per run. When a limit is reached the sentence stays as it is, the
finding is recorded as left unrepaired with the reason, the run goes on, and the
finding keeps its release effect.

Synthetic run directory and fake rewriters; no model call, no paid call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import finalize  # noqa: E402

STUCK_SENTENCE = "The stacked model flagged 1,035 students in the held-out partition."
TEX = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Results}\n"
    "\n"
    "The stacked model flagged 1,024 students in the held-out partition.\n"
    "\n"
    + STUCK_SENTENCE
    + "\n"
    "\n"
    "The claim one cites 1,111 students in the held-out partition.\n"
    "\n"
    "The claim two cites 1,222 students in the held-out partition.\n"
    "\n"
    "The claim three cites 1,333 students in the held-out partition.\n"
    "\n"
    "The claim four cites 1,444 students in the held-out partition.\n"
    "\n"
    "\\end{document}\n"
)


def _finding(code: str = "duplicate_quantity_value", span: str = STUCK_SENTENCE) -> dict:
    return {
        "code": code,
        "severity": "major",
        "where_a": "Results p.5",
        "span_a": "The stacked model flagged 1,024 students in the held-out partition.",
        "where_b": "Discussion p.9",
        "span_b": span,
        "fix_instruction": "Change span B to 1,024.",
    }


def _ctx(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(output_dir=str(tmp_path), truncation_records=[])


def _fake_raw(findings: list[dict]):
    text = json.dumps({"consistency_findings": findings})

    def raw(ctx, config, prompt, log) -> dict:
        return {
            "text": text,
            "truncated": False,
            "error": None,
            "model": "fake-reviewer",
            "max_tokens": 32768,
        }

    return raw


def _config(**overrides) -> dict:
    block = {
        "enabled": True,
        "max_tokens": 32768,
        "max_rewrites": 2,
        "severity_floor": "major",
    }
    block.update(overrides)
    return {"verification": {"consistency_review": block}}


def _patch(
    monkeypatch: pytest.MonkeyPatch, findings: list[dict], rewriter_factory
) -> None:
    monkeypatch.setattr(finalize, "_consistency_raw_response", _fake_raw(findings))
    monkeypatch.setattr(finalize, "_make_consistency_rewriter", rewriter_factory)
    monkeypatch.setattr(finalize, "_build_consistency_evidence", lambda *a, **k: {})
    monkeypatch.setattr(finalize, "_load_consistency_checklist", lambda config: "C1-C6")


def _run(tmp_path: Path, config: dict) -> tuple[str, dict]:
    return finalize._post_write_consistency_review(
        _ctx(tmp_path), config, str(tmp_path), TEX, {}, {}, {}, lambda message: None
    )


_CLAIM_DIGITS = {"one": "111", "two": "222", "three": "333", "four": "444"}


def _claim_span(word: str) -> str:
    return (
        "The claim " + word + " cites 1," + _CLAIM_DIGITS[word]
        + " students in the held-out partition."
    )


def test_a_rejected_rewrite_stops_at_two_attempts_per_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stuck sentence is attempted twice and then recorded as left unrepaired.

    Each round fixes one of four other findings so the round loop keeps going
    past the stuck finding's second attempt; the third round hits the
    2-attempt-per-sentence cap.
    """
    findings = [_finding()]
    for index, word in enumerate(("one", "two", "three", "four"), start=1):
        span = _claim_span(word)
        findings.append(_finding("fix_" + str(index), span=span))
    attempts: dict[str, int] = {}

    def factory(ctx, config, log, **kwargs):
        def rewriter(instruction: str, sentence: str, finding=None) -> str:
            code = str((finding or {}).get("code") or "")
            attempts[code] = attempts.get(code, 0) + 1
            if code == "duplicate_quantity_value":
                return ""  # every attempt rejected
            target = int(code.split("_")[1])
            if attempts[code] >= target:
                return sentence + " (verified)"
            return ""

        return rewriter

    _patch(monkeypatch, findings, factory)
    new_tex, record = _run(tmp_path, _config(max_rewrites=5))
    stuck = next(
        item for item in record["findings"] if item["code"] == "duplicate_quantity_value"
    )
    assert stuck["status"] == "logged"
    assert stuck["rewrite_rounds"] == 2
    assert stuck["sentence_attempt"] == 2
    assert "2-rewrite-attempt limit" in stuck["reason"]
    assert record["rewrite_limits"]["sentence_attempts"]["limit"] == 2
    assert record["rewrite_limits"]["sentence_attempts"]["reached"] is True
    assert record["n_unrepaired_by_limit"] >= 1
    assert "1,035" in new_tex  # the stuck sentence is kept as it is


def test_the_sixty_call_limit_stops_the_step_and_keeps_every_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def factory(ctx, config, log, **kwargs):
        def rewriter(instruction: str, sentence: str, finding=None) -> str:
            budget = getattr(ctx, "_consistency_call_budget")
            while budget.spend():
                pass  # spend the whole step budget on the first attempt
            return ""

        return rewriter

    _patch(
        monkeypatch,
        [_finding("duplicate_quantity_value"), _finding("conflicting_number")],
        factory,
    )
    new_tex, record = _run(tmp_path, _config(max_rewrites=2))
    assert record["ran"] is True
    assert record["n_fixed"] == 0
    assert record["rewrite_limits"]["model_calls"]["limit"] == 60
    assert record["rewrite_limits"]["model_calls"]["used"] == 60
    assert record["rewrite_limits"]["model_calls"]["reached"] is True
    reasons = [str(item.get("reason") or "") for item in record["findings"]]
    assert sum("60-model-call limit" in reason for reason in reasons) >= 2
    assert record["n_unrepaired_by_limit"] >= 2
    assert all(item["status"] == "logged" for item in record["findings"])
    # The step still completed and the paper is unchanged.
    assert new_tex == TEX


def test_the_limits_are_recorded_beside_the_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A successful rewrite still records the limits (unreached) so the run's
    # record always carries the step's budget and attempt limits.
    def factory(ctx, config, log, **kwargs):
        def rewriter(instruction: str, sentence: str, finding=None) -> str:
            return "The stacked model flagged 1,024 students in the held-out partition."

        return rewriter

    _patch(monkeypatch, [_finding()], factory)
    (tmp_path / "paper.tex").write_text(TEX, encoding="utf-8")
    new_tex, record = _run(tmp_path, _config(max_rewrites=2))
    assert record["n_fixed"] == 1
    limits = record["rewrite_limits"]
    assert limits["model_calls"]["limit"] == 60
    assert limits["model_calls"]["reached"] is False
    assert limits["sentence_attempts"]["limit"] == 2
    assert limits["sentence_attempts"]["reached"] is False
    assert record["n_unrepaired_by_limit"] == 0
    assert "1,035" not in new_tex
