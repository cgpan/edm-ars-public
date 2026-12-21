"""QMARS v11.0.0 Milestone M3 Tests: SymPy Symbolic Proof & Asymptotic Bias Verifier
+ W3C PROV Lineage Chaining + `qmars verify-theory` CLI (`$0.00` API spend).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qmars.cli import main as qmars_main
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from src.research.symbolic_proof_verifier import (
    PROPOSITION_REGISTRY,
    select_propositions_for_study,
)


def test_m3_all_six_builtin_sympy_propositions_prove_algebraically() -> None:
    assert len(PROPOSITION_REGISTRY) == 7
    for pid, fn in PROPOSITION_REGISTRY.items():
        res = fn()
        assert res.proposition_id == pid
        assert res.verified, f"Proposition {pid} failed SymPy verification!"
        assert len(res.canonical_expr_sha256) == 64
        assert len(res.symbolic_identities_checked) >= 3
        assert res.latex_statement


def test_m3_custom_verify_theory_script_and_w3c_prov_chaining(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rdir = tmp_path / "mbr_study"
    rdir.mkdir()
    (rdir / "paper.tex").write_text(
        "\\documentclass{article}\n\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\begin{document}\nWe analyze Nickell AR(1) dynamic panel EMA bias \\val{results.est}.\n\\end{document}\n",
        encoding="utf-8",
    )
    (rdir / "numbers.tex").write_text("\\defineval{results.est}{0.412}\n", encoding="utf-8")
    (rdir / "results.json").write_text(
        json.dumps(
            {
                "est": 0.412,
                "simulation_cells": {
                    "mcar_t120_baseline": {
                        "arm_a": {"bias": -0.004, "rmse": 0.032, "coverage": 0.948},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (rdir / "verify_theory.py").write_text(
        "import sympy as sp\n"
        "phi, T = sp.symbols('phi T', positive=True)\n"
        "assert sp.limit(-(1 + phi) / (T - 1), T, sp.oo) == 0\n"
        "print('Custom SymPy dynamic panel limit verified.')\n",
        encoding="utf-8",
    )

    auto_props = select_propositions_for_study(rdir)
    assert "nickell_ar1_within_bias" in auto_props

    rc = qmars_main(["verify-theory", "--run-dir", str(rdir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[QMARS verify-theory] PASS" in out
    assert (rdir / "symbolic_proof_report.json").is_file()

    emit_provenance_bundle(rdir, track="methodology")
    vb = verify_pipeline_bundle(rdir)
    assert vb["verified"], vb["errors"]

    # Tampering symbolic_proof_report.json to verified=False must fail verify_pipeline_bundle!
    bad_sym = json.loads((rdir / "symbolic_proof_report.json").read_text(encoding="utf-8"))
    bad_sym["verified"] = False
    (rdir / "symbolic_proof_report.json").write_text(json.dumps(bad_sym, indent=2) + "\n", encoding="utf-8")
    emit_provenance_bundle(rdir, track="methodology")
    vb_failed = verify_pipeline_bundle(rdir)
    assert not vb_failed["verified"]
    assert any("symbolic_proof_report.json" in e for e in vb_failed["errors"])


def test_m3_fair_cate_study_does_not_leak_nickell_from_mbr_or_mathematics(tmp_path: Path) -> None:
    rdir = tmp_path / "fair_cate_jebs"
    rdir.mkdir()
    (rdir / "frozen_protocol.json").write_text(
        json.dumps(
            {
                "title": "Multilevel Fair-CATE Projection on Mathematics Achievement",
                "references_note": "Extends Suk et al. (2026, Multivariate Behavioral Research) fairness-constrained CATE.",
            }
        ),
        encoding="utf-8",
    )
    auto_props = select_propositions_for_study(rdir)
    assert "fair_cate_l2_dual_projection" in auto_props
    assert "nickell_ar1_within_bias" not in auto_props
