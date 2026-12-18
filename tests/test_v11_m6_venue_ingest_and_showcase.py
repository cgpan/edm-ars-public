"""QMARS v11.0.0 Milestone M6 Tests: Zero-Shot PDF Corpus Venue Ingester (`qmars ingest-venue`),
Registered `JREE` & `JEM` Profiles, and Zero-Shot `VenueParityComparator` Evaluation (`$0.00` API spend).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from qmars.cli import main as qmars_main
from src.research.venue_parity import VenueParityComparator
from src.venues import load_venue


def _create_synthetic_published_pdf(pdf_path: Path, *, n_pages: int = 8, include_equations: bool = True) -> None:
    """Render a multi-page text-bearing vector PDF via Matplotlib PdfPages (`$0.00`)."""
    from matplotlib.backends.backend_pdf import PdfPages

    para = (
        "Quantitative educational and psychological methodology requires rigorous finite-sample "
        "variance estimation, crossed factorial simulation designs, and transparent empirical "
        "illustrations across clustered hierarchical populations (Rubin, 1987; Morris, 2019; "
        "Pustejovsky, 2018; Bell, 2002; Lumley, 2004). "
    ) * 18

    with PdfPages(pdf_path) as pdf:
        for p in range(n_pages):
            fig = plt.figure(figsize=(8.5, 11.0))
            if p == 0:
                txt = (
                    "Abstract: This methodological article evaluates small-sample cluster-robust "
                    "inference across crossed hierarchical simulation regimes and empirical school data "
                    "with replication code available at https://osf.io/example.\n"
                    "Keywords: cluster-robust variance, Monte Carlo simulation\n"
                    "1. Introduction\n" + para
                )
            elif p < n_pages - 1:
                eq_block = "\ntheta_hat = beta_0 + beta_1 X   (1)\nVar(theta_hat) = sigma^2 / n   (2)\n" if include_equations else "\n"
                tbl_block = f"\nTable {p} Monte Carlo Bias and Coverage\nFigure {p} Faceted Coverage Profile\n"
                txt = f"Section {p + 1}\n" + para + eq_block + tbl_block
            else:
                refs = "\n".join(
                    [f"Author{i}, A. ({1990 + (i % 35)}). Methodological paper {i}. Journal, {i}, 1-20." for i in range(1, 38)]
                )
                txt = "Appendix A\nAdditional derivations.\nReferences\n" + refs
            fig.text(0.08, 0.94, txt, va="top", ha="left", fontsize=8.5, wrap=True)
            pdf.savefig(fig)
            plt.close(fig)


def test_m6_zero_shot_ingest_venue_cli_and_pure_ascii_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "sample_biometrics_pdfs"
    corpus_dir.mkdir()
    for idx in range(3):
        _create_synthetic_published_pdf(corpus_dir / f"paper_{idx + 1}.pdf", n_pages=7 + idx, include_equations=True)

    out_yaml = tmp_path / "biometrics_custom.yaml"
    out_json = tmp_path / "biometrics_ingest.json"
    rc = qmars_main(
        [
            "ingest-venue",
            "--pdf-dir",
            str(corpus_dir),
            "--venue-id",
            "BIOMETRICS_TEST",
            "--full-name",
            "Biometrics Quantitative Test — Edition",
            "--output-yaml",
            str(out_yaml),
            "--output-json",
            str(out_json),
        ]
    )
    stdout = capsys.readouterr().out
    assert rc == 0
    assert "[QMARS ingest-venue] BIOMETRICS_TEST" in stdout
    assert out_yaml.is_file()
    assert out_json.is_file()

    # Strictly 7-bit ASCII even though --full-name had an em-dash!
    raw_bytes = out_yaml.read_bytes()
    raw_bytes.decode("ascii")

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["n_pdfs_profiled"] == 3
    assert rep["norms"]["refs"]["median"] >= 30
    assert rep["norms"]["display_equations"]["median"] >= 4


def test_m6_registered_jree_and_jem_profiles_load_and_evaluate_in_venue_parity(tmp_path: Path) -> None:
    jree = load_venue("JREE")
    jem = load_venue("JEM")
    assert jree.full_name == "Journal of Research on Educational Effectiveness"
    assert jem.full_name == "Journal of Educational Measurement"
    assert jree.lsar_venue == "JREE"
    assert jem.lsar_venue == "JEM"

    # Pure 7-bit ASCII check on both registered venue YAMLs
    repo_root = Path(__file__).resolve().parents[1]
    (repo_root / "data_registry" / "venues" / "jree.yaml").read_bytes().decode("ascii")
    (repo_root / "data_registry" / "venues" / "jem.yaml").read_bytes().decode("ascii")

    # Zero-shot VenueParityComparator runs cleanly on both JREE and JEM
    rdir = tmp_path / "dummy_jem_run"
    rdir.mkdir()
    (rdir / "paper.tex").write_text("\\documentclass{article}\\begin{document}Test.\\end{document}", encoding="utf-8")
    comp = VenueParityComparator()
    rep_jem = comp.evaluate(rdir, venue="JEM", track="methodology", write_report=False)
    rep_jree = comp.evaluate(rdir, venue="JREE", track="empirical", write_report=False)
    assert rep_jem.venue == "JEM"
    assert rep_jree.venue == "JREE"
