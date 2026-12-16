"""Offline unit tests for V7 Post-Compile PDF Falsifier + Bounded Surgical Repair Loop."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.cost import TokenUsage
from src.pdf_falsifier_repair import (
    build_macro_expanded_index,
    locate_pdf_quote_in_tex,
    parse_audit_findings,
    run_pdf_falsifier_repair_loop,
)


def _sample_tex_and_macros() -> tuple[str, dict[str, str]]:
    macros = {
        "results.imbalance_handling.models.RandomForest.minority_pct": r"0.04\%",
        "results.imbalance_handling.models.RandomForest.n_positive": "609",
        "results.imbalance_handling.models.RandomForest.n_negative": "13{,}346",
        "results.probability_calibration.base_rate_train": "0.04",
        "results.measurement_results.P5_dif.ITSEX.items.3.delta_pseudo_r2": ".0001",
        "results.measurement_results.P5_dif.ITSEX.items.2.delta_pseudo_r2": ".004",
        "results.measurement_results.P5_dif.ITSEX.items.6.delta_pseudo_r2": ".0004",
    }
    tex = r"""\documentclass[man]{apa7}
\title{Sample Study}
\abstract{The training set contains a proportion of \val{results.imbalance_handling.models.RandomForest.minority_pct} positive cases across \val{results.imbalance_handling.models.RandomForest.n_positive} positives. Results were stable across folds.}
\begin{document}
\maketitle
\section{Results}

The training partition carries a similar minority share, a proportion of \val{results.imbalance_handling.models.RandomForest.minority_pct} positive cases across \val{results.imbalance_handling.models.RandomForest.n_positive} positives and \val{results.imbalance_handling.models.RandomForest.n_negative} negatives \parencite{smith2020}. The remaining six items range from \val{results.measurement_results.P5_dif.ITSEX.items.3.delta_pseudo_r2} to \val{results.measurement_results.P5_dif.ITSEX.items.2.delta_pseudo_r2}.

\begin{table}[t]
\begin{tabular}{lr}
\toprule
Item & Mean \\
\midrule
Item One & 2.36 \\
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item \textit{Note.} Response distribution gives recorded percentages (with negatively worded items reverse-coded prior to analysis); mean and SD are on this aligned response scale. Missing (\%) uses each item's own denominator.
\end{tablenotes}
\end{table}

\end{document}
"""
    return tex, macros


def test_macro_expanded_index_anchors_prose_abstract_and_tablenotes_while_protecting_tabular() -> None:
    tex, macros = _sample_tex_and_macros()

    # 1. Body prose spanning \val{} macros rendered as 0.04% and 13,346
    loc1 = locate_pdf_quote_in_tex(
        tex,
        "The training partition carries a similar minority share, a proportion of 0.04% positive cases across 609 positives and 13,346 negatives.",
        macros,
    )
    assert loc1 is not None
    assert loc1["is_abstract"] is False
    assert loc1["mode"] == "sentence"
    assert r"\val{results.imbalance_handling.models.RandomForest.minority_pct}" in loc1["span_text"]
    assert r"\parencite{smith2020}" in loc1["span_text"]

    # 2. Second sentence in same paragraph with DIF range macros
    loc2 = locate_pdf_quote_in_tex(
        tex,
        "The remaining six items range from .0001 to .004.",
        macros,
    )
    assert loc2 is not None
    assert r"items.2.delta_pseudo_r2" in loc2["span_text"]

    # 3. Preamble \abstract{...} sentence (apa7 layout!)
    loc_abs = locate_pdf_quote_in_tex(
        tex,
        "The training set contains a proportion of 0.04% positive cases across 609 positives.",
        macros,
    )
    assert loc_abs is not None
    assert loc_abs["is_abstract"] is True
    assert not loc_abs["span_text"].startswith(r"\abstract{")
    assert "}" not in loc_abs["span_text"].replace(r"\val{results.imbalance_handling.models.RandomForest.minority_pct}", "").replace(r"\val{results.imbalance_handling.models.RandomForest.n_positive}", "")

    # 4. Tablenotes prose (preserves \item \textit{Note.} outside editable span)
    loc_note = locate_pdf_quote_in_tex(
        tex,
        "mean and SD are on this aligned response scale.",
        macros,
    )
    assert loc_note is not None
    assert r"\item" not in loc_note["span_text"]
    assert r"\textit{Note.}" not in loc_note["span_text"]
    assert "aligned response scale" in loc_note["span_text"]

    # 5. Tabular body cells MUST be protected (never edited!)
    loc_tab = locate_pdf_quote_in_tex(tex, "Item One & 2.36", macros)
    assert loc_tab is None


def test_parse_audit_findings_fail_closed_on_unknown_severity() -> None:
    raw = """```json
    {"findings": [
      {"severity": "error", "page": 3, "quote": "bad claim", "record": "k=1", "why": "wrong"},
      {"severity": "warning", "page": 4, "quote": "mild note", "record": "k=2", "why": "ambiguous"},
      {"severity": "severe", "page": 5, "quote": "weird sev", "record": "k=3", "why": "unknown severity fails closed"}
    ]}
    ```"""
    findings, status = parse_audit_findings(raw)
    assert status == "parsed"
    assert len(findings) == 3
    assert findings[0]["is_error"] is True
    assert findings[1]["is_error"] is False
    assert findings[2]["is_error"] is True
    assert findings[2]["severity_recognised"] is False


def _write_fake_run(tmp_path: Path, tex: str, macros: dict[str, str]) -> Path:
    (tmp_path / "paper.tex").write_text(tex, encoding="utf-8")
    # Write a minimal valid PDF via fitz or raw PDF bytes so paper.pdf exists.
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    nums_lines = [r"\providecommand{\val}[1]{}"]
    for k, v in macros.items():
        nums_lines.append(rf"\expandafter\newcommand\csname num@{k}\endcsname{{{v}}}")
    (tmp_path / "numbers.tex").write_text("\n".join(nums_lines) + "\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps({"analytic_n": 13955}), encoding="utf-8")
    return tmp_path


def test_repair_loop_fixes_wrong_macro_and_stops_clean_on_pass2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex, macros = _sample_tex_and_macros()
    run_dir = _write_fake_run(tmp_path, tex, macros)
    monkeypatch.setattr(
        "src.pdf_falsifier_repair.extract_pdf_pages_text",
        lambda _p: "=== PAGE 1 ===\nThe remaining six items range from .0001 to .004.",
    )

    audit_calls = {"n": 0}

    def fake_audit(_prompt: str) -> tuple[str, str | None, TokenUsage]:
        audit_calls["n"] += 1
        u = TokenUsage(agent="pdf_falsifier_audit", model="deepseek-flash", provider="deepseek", prompt_tokens=1000, completion_tokens=200)
        if audit_calls["n"] == 1:
            return (
                json.dumps(
                    {
                        "findings": [
                            {
                                "severity": "error",
                                "page": 1,
                                "quote": "The remaining six items range from .0001 to .004.",
                                "record": "results.measurement_results.P5_dif.ITSEX.items.6.delta_pseudo_r2 = 0.000369 (.0004)",
                                "why": "Remaining six items top out at .0004 (items.6), not .004 (items.2).",
                            }
                        ]
                    }
                ),
                "stop",
                u,
            )
        return json.dumps({"findings": []}), "stop", u

    def fake_repair(prompt: str) -> tuple[str, TokenUsage]:
        # Swap placeholder 2 (\val{...items.2...}) to verified \val{...items.6...}
        u = TokenUsage(agent="pdf_falsifier_repair", model="deepseek-flash", provider="deepseek", prompt_tokens=300, completion_tokens=50)
        assert "items.6.delta_pseudo_r2" in prompt
        return (
            r"The remaining six items range from ⟦1⟧ to \val{results.measurement_results.P5_dif.ITSEX.items.6.delta_pseudo_r2}.",
            u,
        )

    compile_calls = {"n": 0}

    def fake_compile() -> dict[str, Any]:
        compile_calls["n"] += 1
        return {"clean": True, "errors_after": 0}

    report = run_pdf_falsifier_repair_loop(
        str(run_dir),
        {"v7": {"pdf_falsifier_repair": {"enabled": True, "max_passes": 2, "provider": "deepseek", "model": "deepseek-flash"}}},
        compile_fn=fake_compile,
        audit_call=fake_audit,
        repair_call=fake_repair,
    )
    assert report["ran"] is True
    assert report["stopped_reason"] == "clean"
    assert report["passes_executed"] == 2
    assert report["total_repairs_applied"] == 1
    assert compile_calls["n"] == 1
    updated_tex = (run_dir / "paper.tex").read_text(encoding="utf-8")
    assert r"items.6.delta_pseudo_r2" in updated_tex
    assert r"items.2.delta_pseudo_r2" not in updated_tex
    assert (run_dir / "pdf_falsifier_repair.json").is_file()


def test_repair_loop_rolls_back_on_compile_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex, macros = _sample_tex_and_macros()
    run_dir = _write_fake_run(tmp_path, tex, macros)
    monkeypatch.setattr(
        "src.pdf_falsifier_repair.extract_pdf_pages_text",
        lambda _p: "=== PAGE 1 ===\nThe remaining six items range from .0001 to .004.",
    )

    def fake_audit(_prompt: str) -> tuple[str, str | None, TokenUsage]:
        u = TokenUsage(agent="pdf_falsifier_audit", model="deepseek-flash", provider="deepseek")
        return (
            json.dumps(
                {
                    "findings": [
                        {
                            "severity": "error",
                            "page": 1,
                            "quote": "The remaining six items range from .0001 to .004.",
                            "record": "results.measurement_results.P5_dif.ITSEX.items.6.delta_pseudo_r2 = 0.000369",
                            "why": "Top is .0004, not .004.",
                        }
                    ]
                }
            ),
            "stop",
            u,
        )

    def fake_repair(_prompt: str) -> tuple[str, TokenUsage]:
        u = TokenUsage(agent="pdf_falsifier_repair", model="deepseek-flash", provider="deepseek")
        return (
            r"The remaining six items range from ⟦1⟧ to \val{results.measurement_results.P5_dif.ITSEX.items.6.delta_pseudo_r2}.",
            u,
        )

    comp_attempts = {"n": 0}

    def failing_then_clean_compile() -> dict[str, Any]:
        comp_attempts["n"] += 1
        return {"clean": comp_attempts["n"] > 1, "errors_after": 1 if comp_attempts["n"] == 1 else 0}

    report = run_pdf_falsifier_repair_loop(
        str(run_dir),
        {"v7": {"pdf_falsifier_repair": {"enabled": True, "max_passes": 2}}},
        compile_fn=failing_then_clean_compile,
        audit_call=fake_audit,
        repair_call=fake_repair,
    )
    assert report["stopped_reason"] == "compile_rollback"
    assert report["total_repairs_applied"] == 0
    assert comp_attempts["n"] == 2
    assert (run_dir / "paper.tex").read_text(encoding="utf-8") == tex


def test_repair_loop_stops_early_when_findings_are_unanchored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex, macros = _sample_tex_and_macros()
    run_dir = _write_fake_run(tmp_path, tex, macros)
    monkeypatch.setattr("src.pdf_falsifier_repair.extract_pdf_pages_text", lambda _p: "=== PAGE 1 ===\nFigure")
    audit_calls = {"n": 0}

    def fake_audit(_prompt: str) -> tuple[str, str | None, TokenUsage]:
        audit_calls["n"] += 1
        u = TokenUsage(agent="pdf_falsifier_audit", model="deepseek-flash", provider="deepseek")
        return (
            json.dumps(
                {
                    "findings": [
                        {
                            "severity": "error",
                            "page": 22,
                            "quote": "Prioritize (value = .53; n = 3,697)",
                            "record": "figures_metadata.1.collision_audit.collisions",
                            "why": "Overlapping leaf labels inside matplotlib PNG.",
                        }
                    ]
                }
            ),
            "stop",
            u,
        )

    report = run_pdf_falsifier_repair_loop(
        str(run_dir),
        {"v7": {"pdf_falsifier_repair": {"enabled": True, "max_passes": 2}}},
        compile_fn=lambda: {"clean": True},
        audit_call=fake_audit,
        repair_call=lambda _p: ("", TokenUsage(agent="r", model="m", provider="deepseek")),
    )
    assert audit_calls["n"] == 1
    assert report["stopped_reason"] == "no_applicable_repairs"
    assert len(report["passes"][0]["unanchored"]) == 1


def test_validate_factual_repair_rejects_raw_code_identifiers_in_prose() -> None:
    from src import rewrite_contract
    from src.agents.micro_falsifier import validate_factual_repair

    orig = "The planned models are fixed: reliability, confirmatory factor analysis, and invariance."
    masked, mapping = rewrite_contract.protect(orig)
    bad = "The planned models are fixed, while an extra block exists in results.json.measurement_results."
    ok, reasons, _ = validate_factual_repair(
        orig, masked, bad, mapping, allowed_keys=[], mode="sentence"
    )
    assert ok is False
    assert any("raw code/JSON identifier" in r for r in reasons)

    good = "The planned models are fixed, while an unrequested calibration block was also recorded in the analysis output."
    ok2, reasons2, _ = validate_factual_repair(
        orig, masked, good, mapping, allowed_keys=[], mode="sentence"
    )
    assert ok2 is True, reasons2

