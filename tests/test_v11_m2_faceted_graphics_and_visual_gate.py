"""QMARS v11.0.0 Milestone M2 Tests: 2D Faceted Small-Multiples Lattice Graphics,
Design-Aware Empirical Plot Grammar, and PyMuPDF Vector Visual Geometry Gate (`$0.00` API spend).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import figure_contract
from src.research.faceted_displays import (
    audit_pdf_visual_geometry,
    parse_factorial_scenario_axes,
    render_faceted_simulation_grid,
)


def test_m2_faceted_2d_lattice_plots_all_24_crossed_scenarios_with_zero_collisions(tmp_path: Path) -> None:
    sim_cells: dict[str, dict[str, dict[str, float]]] = {}
    for g in (15, 30, 60):
        for icc in ("05", "20"):
            for d in ("0", "25", "50", "100"):
                sk = f"g{g}_icc{icc}_d{d}"
                sim_cells[sk] = {
                    "arm_a_ols_cr1": {
                        "coverage": 0.945 - 0.002 * int(d) + 0.0005 * g,
                        "coverage_mcse": 0.005,
                        "rmse": 0.060 + 0.001 * int(d),
                        "rmse_mcse": 0.001,
                    },
                    "arm_b_lmer_cr2": {
                        "coverage": 0.950 - 0.0002 * int(d),
                        "coverage_mcse": 0.005,
                        "rmse": 0.055 + 0.0003 * int(d),
                        "rmse_mcse": 0.001,
                    },
                }

    parsed = parse_factorial_scenario_axes(list(sim_cells.keys()))
    assert parsed["structured"]
    assert parsed["x_factor"] == "Omit"
    assert len(parsed["ordered_panels"]) == 6  # 3 G levels x 2 ICC levels

    results_obj = {
        "replications_executed": 1900,
        "methods": ["arm_a_ols_cr1", "arm_b_lmer_cr2"],
        "arm_display_labels": {
            "arm_a_ols_cr1": {"short": "OLS CR1", "full": "OLS with CR1 Sandwich"},
            "arm_b_lmer_cr2": {"short": "REML CR2", "full": "REML MixedLM with Bell-McCaffrey CR2"},
        },
        "simulation_cells": sim_cells,
    }
    info = render_faceted_simulation_grid(results_obj, tmp_path, metric="coverage_and_rmse")
    assert info["layout_kind"] == "faceted_2d_2x3"
    assert info["n_scenarios_total"] == 24
    assert info["n_scenarios_plotted"] == 24

    audit = audit_pdf_visual_geometry(
        info["figure_path"],
        plotted_scenarios=info["n_scenarios_plotted"],
        total_scenarios=info["n_scenarios_total"],
        caption_text="Empirical 95% coverage across all 24 evaluated scenarios.",
    )
    assert audit.passed, [f.to_dict() for f in audit.findings]
    assert audit.error_count == 0


def test_m2_horizontal_cleveland_fallback_plots_all_irregular_scenarios_cleanly(tmp_path: Path) -> None:
    sim_cells = {
        f"regime_{idx:02d}": {
            "arm_a": {"coverage": 0.93, "coverage_mcse": 0.005, "rmse": 0.08, "rmse_mcse": 0.002},
            "arm_b": {"coverage": 0.95, "coverage_mcse": 0.005, "rmse": 0.06, "rmse_mcse": 0.002},
        }
        for idx in range(1, 15)
    }
    results_obj = {
        "replications_executed": 1900,
        "methods": ["arm_a", "arm_b"],
        "arm_display_labels": {"arm_a": "Classical OLS", "arm_b": "Doubly Robust AIPW"},
        "dgp_display_labels": {f"regime_{idx:02d}": f"Scenario {idx:02d}" for idx in range(1, 15)},
        "simulation_cells": sim_cells,
    }
    info = render_faceted_simulation_grid(results_obj, tmp_path, out_filename="cleveland_test.pdf")
    assert info["layout_kind"] == "horizontal_cleveland_full_grid"
    assert info["n_scenarios_plotted"] == 14
    audit = audit_pdf_visual_geometry(info["figure_path"])
    assert audit.passed, [f.to_dict() for f in audit.findings]


def test_m2_visual_geometry_gate_catches_collisions_code_leaks_and_caption_overclaims(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "colliding_labels.pdf"
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot([0, 1], [0, 1])
    # Deliberately draw two colliding labels at virtually identical coordinates AND leak raw phi0p5 / arm_a_ols
    ax.text(0.45, 0.50, "Scenario phi0p5 Long Colliding Label A", fontsize=11)
    ax.text(0.46, 0.505, "Scenario arm_a_ols Long Colliding Label B", fontsize=11)
    fig.savefig(bad_pdf, format="pdf")
    plt.close(fig)

    rep = audit_pdf_visual_geometry(
        bad_pdf,
        plotted_scenarios=10,
        total_scenarios=20,
        caption_text="Performance across all evaluated scenarios.",
    )
    assert not rep.passed
    codes = {f.code for f in rep.findings}
    assert "TEXT_BBOX_OVERLAP" in codes
    assert "RAW_CODE_IN_FIGURE_TEXT" in codes
    assert "CAPTION_SCENARIO_COUNT_OVERCLAIM" in codes


def test_m2_design_aware_empirical_forest_and_overlap_labels() -> None:
    labels = {"math_rank_pct": "mathematics percentile rank"}
    did_results = {
        "estimand": "DID_GAP_CHANGE",
        "analytic_n": 16862,
        "estimates": {
            "M1": {
                "method_name": "Unadjusted 2x2 DiD",
                "point_estimate": -1.905,
                "ci_lower": -3.10,
                "ci_upper": -0.71,
            }
        },
        "propensity_scores": {
            "treated": [0.35 + 0.01 * (i % 20) for i in range(40)],
            "comparison": [0.30 + 0.01 * (i % 20) for i in range(40)],
        },
    }
    dr = {"outcome_variable": "math_rank_pct", "outcome_type": "continuous", "analytic_n": 16862}

    f_entry = dict(figure_contract.DISPLAY_PRODUCER_REGISTRY["cau_fig1_forest"], id="cau_fig1_forest")
    _fn_f, kw_f = figure_contract._fallback_forest(f_entry, did_results, dr, labels, "causal")
    assert "treatment effect" not in kw_f["x_label"].lower()
    assert "cross-cohort rank-gap difference" in kw_f["x_label"]

    o_entry = {"id": "cau_fig3_overlap", "title": "Propensity-score overlap"}
    _fn_o, kw_o = figure_contract._fallback_overlap(o_entry, did_results, dr, labels, "causal")
    grp_keys = list(kw_o["groups"].keys())
    assert all("treated" not in k.lower() for k in grp_keys)
    assert kw_o["x_label"] == "Estimated group propensity score"
