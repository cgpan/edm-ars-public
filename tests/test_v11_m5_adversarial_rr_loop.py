"""QMARS v11.0.0 Milestone M5 Tests: 3-Referee Adversarial R&R Engine (`qmars revise-rr --offline`)
& Point-by-Point `RESPONSE_TO_REVIEWERS.pdf` Compiler (`$0.00` API spend).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmars.cli import main as qmars_main
from qmars.provenance_dag import verify_pipeline_bundle
from src.research.faceted_displays import audit_pdf_visual_geometry
from src.research.protocol import PerformanceTarget, SimulationProtocol


def test_m5_offline_rr_loop_upgrades_methodology_bundle_and_compiles_response_pdf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cdir = tmp_path / "meth_rr_candidate"
    cdir.mkdir()
    (cdir / "tables").mkdir()
    (cdir / "figures").mkdir()

    # Build a 12-cell crossed factorial grid (3 G x 4 Omit)
    dgp_cells = [f"g{g}_icc10_d{d}" for g in (15, 30, 60) for d in (0, 25, 50, 100)]
    proto = SimulationProtocol(
        title="Cluster-Robust Variance and Plausible-Value Croon Correction",
        gap_type="assumption_relaxation",
        aims="Evaluate Croon correction across 12 crossed cluster scenarios.",
        data_generating_mechanism="12-cell crossed factorial grid over G and omit severity.",
        estimands="Structural slope beta = 0.50.",
        methods="arm_a_naive_fsr vs arm_b_croon_cr2",
        performance_measures=(PerformanceTarget(measure="coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261218,),
        software="Python 3.12 + SymPy",
        gap_memo_sha256="b" * 64,
        extra={"arms": ["arm_a_naive_fsr", "arm_b_croon_cr2"], "dgp_cells": dgp_cells},
    )
    p_sha = proto.digest()
    (cdir / "frozen_protocol.json").write_text(
        json.dumps({"protocol": proto.to_dict(), "protocol_sha256": p_sha}, indent=2),
        encoding="utf-8",
    )
    (cdir / "generated_sim.py").write_text(
        "import numpy as np\ndef run_croon():\n    return 0.5\n",
        encoding="utf-8",
    )
    sim_cells = {
        sk: {
            "arm_a_naive_fsr": {"bias": -0.04, "rmse": 0.08, "rmse_mcse": 0.002, "coverage": 0.88, "coverage_mcse": 0.007},
            "arm_b_croon_cr2": {"bias": 0.002, "rmse": 0.05, "rmse_mcse": 0.002, "coverage": 0.95, "coverage_mcse": 0.005},
        }
        for sk in dgp_cells
    }
    (cdir / "results.json").write_text(
        json.dumps(
            {
                "venue": "PSYCHOMETRIKA",
                "protocol_sha256": p_sha,
                "replications_executed": 1900,
                "methods": ["arm_a_naive_fsr", "arm_b_croon_cr2"],
                "arm_display_labels": {
                    "arm_a_naive_fsr": "Naive FSR",
                    "arm_b_croon_cr2": "Croon CR2",
                },
                "simulation_cells": sim_cells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (cdir / "numbers.tex").write_text("\\defineval{results.replications_executed}{1900}\n", encoding="utf-8")
    (cdir / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\begin{document}\n"
        "\\section{Theoretical Framework}\n"
        "We analyze Croon plausible value factor score attenuation over $R = \\val{results.replications_executed}$ replications.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    has_pdflatex = shutil.which("pdflatex") is not None or Path("/Library/TeX/texbin/pdflatex").is_file()
    cli_args = ["revise-rr", "--run-dir", str(cdir), "--venue", "PSYCHOMETRIKA", "--offline", "--json"]
    if not has_pdflatex:
        cli_args.append("--no-pdf")

    rc = qmars_main(cli_args)
    out_raw = capsys.readouterr().out
    rep = json.loads(out_raw)
    assert rc == 0
    assert rep["api_spend_usd"] == 0.0
    assert rep["n_items_resolved"] == rep["n_items_total"]
    assert rep["provenance_verified"] is True
    assert (cdir / "symbolic_proof_report.json").is_file()
    assert (cdir / "protocol_fidelity_report.json").is_file()
    assert (cdir / "editor_decision_letter.json").is_file()
    assert (cdir / "RESPONSE_TO_REVIEWERS.md").is_file()
    assert (cdir / "figures" / "sim_fig1_performance.pdf").is_file()

    fig_audit = audit_pdf_visual_geometry(cdir / "figures" / "sim_fig1_performance.pdf")
    assert fig_audit.passed
    if has_pdflatex:
        assert (cdir / "RESPONSE_TO_REVIEWERS.pdf").is_file()

    vb = verify_pipeline_bundle(cdir)
    assert vb["verified"], vb["errors"]


def test_m5_offline_rr_loop_upgrades_empirical_bundle_with_table3_and_m20_mice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edir = tmp_path / "emp_rr_bundle"
    edir.mkdir()
    (edir / "tables").mkdir()

    rng = np.random.default_rng(20261220)
    n = 360
    female = rng.binomial(1, 0.5, size=n).astype(float)
    ses_hi = rng.binomial(1, 0.45, size=n).astype(float)
    base_score = 50.0 + 3.0 * ses_hi + rng.normal(0.0, 5.0, size=n)
    treat = rng.binomial(1, 0.5, size=n).astype(float)
    y = 60.0 + 2.5 * treat + 0.4 * base_score + 2.0 * ses_hi + rng.normal(0.0, 4.0, size=n)
    base_with_miss = base_score.copy()
    base_with_miss[:25] = np.nan

    pd.DataFrame(
        {
            "Y": y,
            "T": treat,
            "female": female,
            "ses_hi": ses_hi,
            "base_score": base_with_miss,
            "school_id": [f"SCH_{i % 45:02d}" for i in range(n)],
        }
    ).to_csv(edir / "analytic_input.csv", index=False)

    (edir / "research_spec.json").write_text(
        json.dumps({"outcome_variable": "Y", "treatment_variable": "T", "venue": "AERA_OPEN"}, indent=2),
        encoding="utf-8",
    )
    (edir / "results.json").write_text(
        json.dumps({"venue": "AERA_OPEN", "analytic_n": n, "estimates": {"M1": {"ate": 2.50}}}, indent=2),
        encoding="utf-8",
    )
    (edir / "numbers.tex").write_text("\\defineval{results.estimates.M1.ate}{2.500}\n", encoding="utf-8")
    (edir / "paper.tex").write_text(
        "\\documentclass{article}\n\\usepackage{booktabs}\n\\usepackage{threeparttable}\n"
        "\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\begin{document}\n\\section{Results}\nPrimary estimate is \\val{results.estimates.M1.ate}.\n\\end{document}\n",
        encoding="utf-8",
    )

    rc = qmars_main(["revise-rr", "--run-dir", str(edir), "--venue", "AERA_OPEN", "--offline", "--no-pdf", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert rep["api_spend_usd"] == 0.0
    assert (edir / "heterogeneity_placebo_results.json").is_file()
    assert (edir / "tables" / "cau_tab3_heterogeneity_placebo.tex").is_file()
    sens_after = json.loads((edir / "sensitivity_results.json").read_text(encoding="utf-8"))
    assert sens_after["multiple_imputation_rubin"]["m_imputations"] == 20
    assert "trim_lower" in sens_after["overlap_trimmed_aipw"]
    assert verify_pipeline_bundle(edir)["verified"]
