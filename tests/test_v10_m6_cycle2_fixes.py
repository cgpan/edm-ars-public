"""Milestone M6 Cycle-2 Multi-Venue Expansion Systemic Loop-Fix Unit Tests (`$0` API spend).

Covers the systemic loop fixes discovered and resolved during Cycle 2 (`8 / 8` target venues):
1. `src/research/archetypes.py`:
   - `_clean_label` escapes unescaped `%` (`"10% Missing"` -> `r"10\\% Missing"`) so `longtable`
     rows in `tables/sim_tab_a1_full_grid.tex` are never truncated by LaTeX comments.
   - `_humanize_plot_text` decodes decimal-underscore tokens (`icc0_1_cv0_45_g186` -> `ICC=0.1 CV=0.45 G=186`).
2. `src/research/empirical_review_gate.py`:
   - `_parse_review_scores` recovers all 7 `EMPIRICAL_DIMENSIONS` cleanly when an LLM reviewer wraps
     JSON in outer commentary or emits malformed trailing syntax that trips `json.loads`.
3. `src/figure_contract.py` & `src/plot_helpers.py`:
   - `_fallback_love` preserves multi-token snake_case registry covariate names (`expect_ba`) when
     present in `labels` instead of splitting on the first underscore (`expect: ba`).
   - `_display_model_name` and `_reader_estimator_label` preserve DiD / gap-in-gaps labels without
     CamelCase splitting `"DiD"` into `"Di D"` or stripping `"M1 Unadjusted 2x2 DiD"` down to `"OLS"`.
4. `src/empirical_causal_designs.py`:
   - `execute_declared_empirical_sensitivities(..., post_col=...)` estimates composition-adjusted
     gap-in-gaps (`delta_1 - delta_0`) across complete-case, missing-indicator, Barnard-Rubin MI,
     and overlap-trimmed AIPW on `2x2` repeated cross-section DiD panels.
5. `qmars/venue_loop.py`:
   - `compare_venues_for_runs` preserves SHA-256 provenance integrity on already-sealed bundles
     (`verify_pipeline_bundle` stays `verified=True`) and never writes host-absolute paths into
     `venue_parity_report.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from qmars.venue_loop import compare_venues_for_runs
from src.empirical_causal_designs import execute_declared_empirical_sensitivities
from src.figure_contract import _display_model_name, _fallback_love
from src.plot_helpers import _reader_estimator_label
from src.research.archetypes import _clean_label, _humanize_plot_text
from src.research.empirical_review_gate import (
    EMPIRICAL_DIMENSIONS,
    _parse_review_scores,
)
from src.research.venue_parity import VenueParityComparator


def test_c2_archetypes_clean_label_escapes_percent_and_humanizes_decimal_tokens() -> None:
    escaped = _clean_label("Well-Specified MCAR Null Baseline (10% Missing, T=120)")
    assert r"10\% Missing" in escaped
    assert "XPCTSENTINELX" not in escaped
    # Ensure already-escaped \% is not double-escaped
    already = _clean_label(r"Nominal 95\% Coverage")
    assert r"95\%" in already
    assert r"95\\%" not in already

    human = _humanize_plot_text("icc0_1_cv0_45_g186")
    assert "ICC=0.1" in human
    assert "CV=0.45" in human
    assert "G=186" in human


def test_c2_empirical_review_gate_parse_scores_recovers_from_malformed_json() -> None:
    # 1. Valid JSON wrapped in prose commentary outside braces
    prose_wrapped = (
        "Editorial evaluation follows:\n"
        '{"scores": {'
        '"identification_and_estimand_clarity": 7.4, '
        '"design_fidelity_and_exploratory_transparency": 6.8, '
        '"measurement_and_missingness_rigor": 6.5, '
        '"diagnostic_and_sensitivity_honesty": 7.1, '
        '"substantive_domain_contribution": 6.9, '
        '"display_and_reporting_quality": 7.2, '
        '"reproducibility_and_lineage": 6.6'
        '}, "rationale": "Solid gap-in-gaps identification."}\n'
        "End of review."
    )
    parsed_1 = _parse_review_scores(prose_wrapped)
    assert set(parsed_1.keys()) == set(EMPIRICAL_DIMENSIONS)
    assert parsed_1["identification_and_estimand_clarity"] == 7.4
    assert parsed_1["reproducibility_and_lineage"] == 6.6

    # 2. Broken unescaped quote inside rationale that breaks json.loads even after brace slicing
    malformed = (
        '{"scores": {'
        '"identification_and_estimand_clarity": 6.4, '
        '"design_fidelity_and_exploratory_transparency": 6.2, '
        '"measurement_and_missingness_rigor": 6.0, '
        '"diagnostic_and_sensitivity_honesty": 6.7, '
        '"substantive_domain_contribution": 6.3, '
        '"display_and_reporting_quality": 6.5, '
        '"reproducibility_and_lineage": 6.1'
        '}, "summary": "Author notes "widening" without escaping quotes"}'
    )
    parsed_2 = _parse_review_scores(malformed)
    assert parsed_2["identification_and_estimand_clarity"] == 6.4
    assert parsed_2["diagnostic_and_sensitivity_honesty"] == 6.7
    assert parsed_2["reproducibility_and_lineage"] == 6.1


def test_c2_figure_contract_love_and_did_model_labels() -> None:
    results = {
        "balance_diagnostics": {
            "M2": {
                "pre_adjustment_smd": {
                    "expect_ba": -0.42,
                    "female": 0.05,
                },
                "post_adjustment_smd": {
                    "expect_ba": -0.03,
                    "female": 0.01,
                },
            }
        }
    }
    labels = {
        "expect_ba": "Bachelor's degree expectation",
        "female": "Female student",
    }
    _fn, kwargs = _fallback_love(
        entry={"id": "fig_love"},
        results=results,
        data_report={"analytic_n": 16862},
        labels=labels,
        family="love_plot",
    )
    rows = kwargs["rows"]
    rendered_levels = {r["level"] for r in rows}
    assert "Bachelor's degree expectation" in rendered_levels
    assert all("expect" != r["variable"].lower() for r in rows)

    assert _display_model_name("Unadjusted 2x2 DiD") == "Unadjusted 2x2 DiD"
    assert "Di D" not in _display_model_name("Unadjusted 2x2 DiD")
    lbl_m1 = _reader_estimator_label("M1 unadjusted 2x2 DiD")
    assert "did" in lbl_m1.lower() or "difference" in lbl_m1.lower()


def test_c2_did_sensitivity_battery_executes_gap_in_gaps_with_post_col() -> None:
    rng = np.random.default_rng(20261217)
    n = 320
    low_ses = rng.binomial(1, 0.45, size=n).astype(float)
    post = rng.binomial(1, 0.50, size=n).astype(float)
    cov_x = rng.normal(0.0, 1.0, size=n)
    cov_x[rng.random(n) < 0.12] = np.nan
    # True gap-in-gaps interaction = -2.0
    y = 60.0 - 25.0 * low_ses - 1.5 * post - 2.0 * (low_ses * post) + 3.0 * np.nan_to_num(cov_x, nan=0.0) + rng.normal(0.0, 4.0, size=n)
    df = pd.DataFrame(
        {
            "math_pct": y,
            "low_ses_q1": low_ses,
            "post_hsls09": post,
            "parent_ed_z": cov_x,
            "school_id": rng.integers(1, 35, size=n),
            "stu_wt": rng.uniform(0.6, 1.8, size=n),
        }
    )
    res = execute_declared_empirical_sensitivities(
        df,
        outcome_col="math_pct",
        treatment_col="low_ses_q1",
        post_col="post_hsls09",
        covariate_cols=("parent_ed_z",),
        cluster_col="school_id",
        weight_col="stu_wt",
        m_imputations=5,
        seed=42,
    )
    cc_est = float(res["complete_case_primary"]["estimate"])
    mi_est = float(res["multiple_imputation_rubin"]["estimate"])
    aipw_est = float(res["overlap_trimmed_aipw"]["estimate"])
    # All three sensitivity estimators target the ~ -2.0 gap-in-gaps interaction, not the -25.0 main SES gap
    assert -6.5 < cc_est < 2.5
    assert -6.5 < mi_est < 2.5
    assert -6.5 < aipw_est < 2.5
    assert int(res["multiple_imputation_rubin"]["m_imputations"]) == 5
    assert float(res["multiple_imputation_rubin"]["between_imputation_var"]) > 0.0


def test_c2_compare_venues_preserves_sealed_provenance_bundle(tmp_path: Path) -> None:
    rdir = tmp_path / "sealed_run"
    rdir.mkdir(parents=True)
    (rdir / "tables").mkdir()
    (rdir / "figures").mkdir()
    (rdir / "results.json").write_text(
        json.dumps({"venue": "MBR", "replications_executed": 1900, "estimates": {"m1": {"ate": 0.25}}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (rdir / "numbers.tex").write_text(
        "\\defineval{results.estimates.m1.ate}{0.250}\n",
        encoding="utf-8",
    )
    (rdir / "paper.tex").write_text(
        "\\documentclass{article}\n\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\begin{document}\nEstimate is \\val{results.estimates.m1.ate}.\n\\end{document}\n",
        encoding="utf-8",
    )
    comp = VenueParityComparator()
    # Write a relative-path venue_parity_report.json before sealing provenance
    rep = comp.evaluate(rdir, venue="MBR", track="methodology", write_report=False)
    rel_payload = rep.to_dict()
    rel_payload["run_dir"] = "output/synthetic_sealed_run"
    (rdir / "venue_parity_report.json").write_text(json.dumps(rel_payload, indent=2) + "\n", encoding="utf-8")

    emit_provenance_bundle(rdir, track="methodology")
    before_vb = verify_pipeline_bundle(rdir)
    assert before_vb["verified"], before_vb["errors"]

    # Running compare_venues_for_runs on an already-sealed bundle must NOT overwrite venue_parity_report.json
    out_json = tmp_path / "comparison.json"
    compare_venues_for_runs([rdir], venue="MBR", track="methodology", output_json=out_json)

    after_vb = verify_pipeline_bundle(rdir)
    assert after_vb["verified"], f"compare_venues_for_runs broke provenance manifest: {after_vb['errors']}"
    saved_vp = json.loads((rdir / "venue_parity_report.json").read_text(encoding="utf-8"))
    assert saved_vp["run_dir"] == "output/synthetic_sealed_run"
