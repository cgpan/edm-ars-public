"""Adapted nature-figure audits (Phase 1e section 3.7).

The vendored scripts are standalone; these tests import them by path (no
subprocess) and check that the APA adaptation actually fires: the text audit
respects the 8 pt floor, the collision audit's geometry self-test passes, and
the upstream originals and license/NOTICE files are present.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fitz")

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "skills" / "figures" / "nature-figure-audit"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclasses look the module up through sys.modules while the class is built
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pdf_with_text(path: Path, size: float) -> None:
    import fitz

    document = fitz.open()
    page = document.new_page(width=468, height=300)
    page.insert_text((72, 150), "A figure label", fontsize=size)
    document.save(str(path))
    document.close()


def _paper_pdf_with_figure(path: Path) -> None:
    """A full page with body text and a figure whose label is 6 pt."""
    import fitz

    document = fitz.open()
    page = document.new_page(width=612, height=792)
    for offset in range(12):
        page.insert_text((72, 100 + 16 * offset), "body text line", fontsize=10)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 2.5))
    axis.plot([0, 1], [0, 1])
    axis.set_xlabel("Very small label", fontsize=6)
    figure.savefig(str(path))
    plt.close(figure)
    document.close()


class TestVendoredAudits:
    def test_licence_notice_and_upstream_copies_are_present(self) -> None:
        assert (AUDIT_DIR / "NOTICE").is_file()
        assert (AUDIT_DIR / "LICENSE-APACHE-2.0").is_file()
        assert (AUDIT_DIR / "ADAPTATIONS.md").is_file()
        for original in ("audit_pdf_text.py", "audit_figure_collisions.py"):
            assert (AUDIT_DIR / "upstream" / original).is_file()
        notice = (AUDIT_DIR / "NOTICE").read_text(encoding="utf-8")
        assert "Apache" in notice
        assert "69817e4dad8bfc52fa4e59a9d8355e4264a4d3a7" in notice
        assert "openrouter" in notice.lower() or "OpenRouter" in notice

    def test_the_text_audit_uses_the_apa_8pt_floor(self) -> None:
        module = _load("audit_pdf_text_apa", AUDIT_DIR / "audit_pdf_text_apa.py")
        parser = module.build_parser() if hasattr(module, "build_parser") else None
        if parser is not None:
            args = parser.parse_args(["dummy.pdf"])
            assert args.min_pt == 8.0
        source = (AUDIT_DIR / "audit_pdf_text_apa.py").read_text(encoding="utf-8")
        assert "default=8.0" in source
        assert "ADAPTED for EDM-ARS" in source

    def test_the_text_audit_fires_on_small_figure_text(self, tmp_path: Path) -> None:
        from src import plot_helpers

        module = _load("audit_pdf_text_apa_2", AUDIT_DIR / "audit_pdf_text_apa.py")
        figure_path = tmp_path / "small.pdf"
        import matplotlib.pyplot as plt

        plot_helpers.apply_style()
        figure, axis = plt.subplots(figsize=(4.5, 2.5))
        axis.plot([0, 1], [0, 1])
        axis.set_xlabel("Too small", fontsize=6)
        figure.savefig(str(figure_path))
        plt.close(figure)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exit_code = module.main([str(figure_path), "--json"])
        assert exit_code == 1
        report = json.loads(buffer.getvalue())
        assert report["minimum_required_pt"] == 8.0
        assert report["below_minimum_count"] >= 1

    def test_the_collision_audit_self_test_passes(self) -> None:
        module = _load("audit_collisions_apa", AUDIT_DIR / "audit_figure_collisions_apa.py")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exit_code = module.main(["--self-test"])
        assert exit_code == 0
        assert "PASS" in buffer.getvalue()

    def test_the_collision_audit_accepts_an_apa_clean_figure(self, tmp_path: Path) -> None:
        from src import plot_helpers

        module = _load("audit_collisions_apa_2", AUDIT_DIR / "audit_figure_collisions_apa.py")
        import numpy as np

        sidecar = plot_helpers.forest_plot(
            [{"label": "Regression adjustment", "estimate": 0.02, "ci_lower": -0.01, "ci_upper": 0.05}],
            str(tmp_path),
            id="forest",
            model="Regression adjustment",
            estimand="average treatment effect",
            sample="analytic sample",
            n=1000,
            x_label="Average treatment effect (probability points)",
        )
        assert sidecar["recorded"] is True
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exit_code = module.main(["--apa", str(tmp_path / "forest.pdf"), "--json"])
        report = json.loads(buffer.getvalue())
        assert exit_code == 0, report
        assert report["verdict"] == "PASS"
