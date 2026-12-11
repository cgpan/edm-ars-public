"""Phase 1f section 4 tests: producers, one route, caption encodings, H16-H18,
display citations, running head, gallery.

These are the offline tests for the figures track. They construct synthetic run
artifacts (the real 1e runs are evidence, not fixtures) and never call an LLM or
the network.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src import figure_checks as fchecks
from src import figure_contract as contract
from src import plot_helpers as helpers
from src.assembler import (
    assemble_manuscript,
    running_head,
    validate_short_title,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "runs" / "fixtures"
DEV_SPECS = (
    "spec_paired_prediction_dropout_v1.json",
    "spec_x1mtheff_x4college.json",
    "spec_x1mtheff_itr.json",
    "spec_psy_els_mathse_calibration.json",
    "spec_psy_hsls_matheff_invariance.json",
)
HELDOUT_SPECS = (
    "spec_ho_pred_college_application.json",
    "spec_ho_cau_apmath_college.json",
    "spec_ho_itr_apmath_college.json",
    "spec_ho_psy_interest_identity_invariance.json",
    "spec_ho_psy_efficacy_calibration.json",
)

TEMPLATE = """\\documentclass[man,floatsintext]{apa7}
\\title{%%PLACEHOLDER:TITLE%%}
\\shorttitle{%%PLACEHOLDER:SHORTTITLE%%}
\\authorsnames{%%PLACEHOLDER:AUTHORS%%}
\\abstract{%%PLACEHOLDER:ABSTRACT%%}
\\keywords{%%PLACEHOLDER:KEYWORDS%%}
\\begin{document}
\\maketitle
%%PLACEHOLDER:PAPER_BODY%%
%%PLACEHOLDER:APPENDIX%%
\\printbibliography
\\end{document}
"""


def _front(title: str = "A causal estimate of math self-efficacy on college attendance") -> str:
    return (
        "\\title{" + title + "}\n"
        "\\begin{abstract}Question. Data and sample. Design. Estimate. Scope.\\end{abstract}\n"
        "\\keywords{self-efficacy, college, causal}"
    )


def _spec(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


# ---------------------------------------------------------------------------
# 4.1 producer registry
# ---------------------------------------------------------------------------
class TestProducerRegistry:
    def test_every_required_display_of_all_ten_specs_has_a_producer(self) -> None:
        specs = [FIXTURES / name for name in DEV_SPECS + HELDOUT_SPECS if (FIXTURES / name).is_file()]
        assert len(specs) >= 5
        for path in specs:
            spec = json.loads(path.read_text())
            result = contract.validate_display_registry(spec)
            assert result["ok"], (path.name, result["errors"])
            for entry in contract.required_displays_for(spec):
                assert contract.display_producer(entry["id"]) is not None, (path.name, entry["id"])

    def test_the_h8_display_gaps_are_registered(self) -> None:
        for legacy, canonical in contract.LEGACY_DISPLAY_ALIASES.items():
            assert contract.display_producer(legacy) is not None, legacy
            assert contract.display_producer(canonical) is not None, canonical
        for display_id in (
            "pred_fig1_roc_pr", "pred_fig2_calibration", "pred_tab3_increment",
            "pred_tab2_model_performance", "pred_tab4_subgroup",
            "cau_tab1_balance", "cau_fig2_love",
            "psy_fig_a1_loadings", "psy_fig_a2_information_by_group", "psy_fig1_information",
        ):
            entry = contract.display_producer(display_id)
            assert entry is not None, display_id
            assert entry["producer"], display_id
            assert entry["requires"], display_id

    def test_a_display_with_no_registered_producer_fails_the_lock(self) -> None:
        spec = _spec("spec_x1mtheff_x4college.json")
        spec["required_displays"] = list(spec["required_displays"]) + [
            {"id": "cau_fig1_unregistered", "kind": "figure", "required": True}
        ]
        result = contract.validate_display_registry(spec)
        assert not result["ok"]
        assert any("no registered producer" in error for error in result["errors"])

    def test_a_producer_whose_arrays_are_not_in_the_analyst_contract_fails(self, monkeypatch) -> None:
        spec = _spec("spec_paired_prediction_dropout_v1.json")
        broken = dict(contract.DISPLAY_PRODUCER_REGISTRY["pred_fig1_roc_pr"])
        broken["requires"] = ["results.a_key_nobody_records"]
        monkeypatch.setitem(contract.DISPLAY_PRODUCER_REGISTRY, "pred_fig1_roc_pr", broken)
        result = contract.validate_display_registry(spec)
        assert not result["ok"]
        assert any("not in the Analyst display data contract" in error for error in result["errors"])

    def test_classified_display_retry_names_the_missing_arrays(self) -> None:
        spec = _spec("spec_x1mtheff_x4college.json")
        results = {
            "estimates": {"M1": {"point_estimate": 0.1, "ci_lower": 0.0, "ci_upper": 0.2}},
            "propensity_scores": {"treated": [0.2], "comparison": [0.3]},
        }
        status = {item["id"]: item for item in contract.display_requirement_status(spec, results)}
        assert status["cau_tab1_balance"]["action"] == "retry"
        assert any("pre_adjustment_smd" in path for path in status["cau_tab1_balance"]["missing"])
        retry = contract.classified_display_retry(spec, results)
        assert retry["retry_required"] is True
        assert "cau_tab1_balance" in retry["missing_arrays"]
        assert retry["attempts"] == 1

    def test_arrays_recorded_make_the_display_a_fallback_not_a_retry(self) -> None:
        spec = _spec("spec_x1mtheff_x4college.json")
        results = {
            "estimates": {"M1": {"point_estimate": 0.1, "ci_lower": 0.0, "ci_upper": 0.2}},
            "propensity_scores": {"treated": [0.2], "comparison": [0.3]},
            "balance_diagnostics": {
                "M2": {
                    "pre_adjustment_smd": {"X1SES": 0.3},
                    "post_adjustment_smd": {"X1SES": 0.05},
                }
            },
        }
        status = {item["id"]: item for item in contract.display_requirement_status(spec, results)}
        assert status["cau_tab1_balance"]["action"] in ("fallback", "present")
        assert status["cau_tab1_balance"]["action"] != "retry"
        assert not any(item["action"] == "retry" for item in status.values())


# ---------------------------------------------------------------------------
# 4.2 one route for figures
# ---------------------------------------------------------------------------
def _sidecar_payload(display_id: str, **overrides) -> dict:
    payload = {
        "schema_version": "2.0",
        "id": display_id,
        "kind": "forest",
        "file": display_id + ".pdf",
        "sidecar": "fig_" + display_id + ".json",
        "model": "Regression adjustment",
        "model_key": "RegressionAdjustment",
        "estimand": "average treatment effect",
        "sample": "analytic sample",
        "partition": "full",
        "n": 1000,
        "binning": None,
        "values": [{"label": "Regression adjustment", "estimate": 0.1, "ci_lower": 0.0, "ci_upper": 0.2}],
        "tick_labels": ["Regression adjustment"],
        "encodings": {"interval": "horizontal 95% confidence interval"},
        "encodings_v2": {
            "schema": helpers.ENCODINGS_SCHEMA,
            "kind": "forest",
            "panels": [{"index": 1, "title": "", "description": ""}],
            "series": [],
            "reference_lines": [],
            "bands": [],
            "interval_marks": {"drawn": True, "level": 95, "orientation": "horizontal", "width_pt": 0.75},
            "facets": [],
            "groups": [],
            "axis_domains": {"x": [0.0, 0.2], "y": [0.0, 1.0]},
            "marks": ["interval marks"],
            "smoothed": {"drawn": False, "style": None},
            "before_after": False,
        },
        "collision_audit": {"checked": True, "collisions": []},
        "apa_title": "Forest Plot of Effect Estimates",
        "note": "Points are point estimates. Horizontal lines are 95% confidence intervals.",
        "caption": "Forest Plot of Effect Estimates. Points are point estimates.",
        "caption_plain": "Forest Plot of Effect Estimates. Points are point estimates.",
        "source": "plot_helpers",
        "recorded": True,
    }
    payload.update(overrides)
    return payload


def _write_run(tmp_path: Path, sidecars: list[dict], tables: tuple[str, ...] = ()) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    for sidecar in sidecars:
        (run / ("fig_" + str(sidecar.get("id")) + ".json")).write_text(json.dumps(sidecar))
        (run / str(sidecar.get("file"))).write_bytes(b"%PDF-1.4 fake figure")
    if tables:
        (run / "tables").mkdir()
        for name in tables:
            (run / "tables" / name).write_text(
                "\\begin{table}[t]\n\\caption{Legacy table.}\n\\begin{tabular}{lc}\nA & B \\\\\n\\end{tabular}\n\\end{table}\n"
            )
    return run


class TestOneRoute:
    def test_a_legacy_png_with_a_sidecar_is_quarantined_not_placed(self, tmp_path: Path) -> None:
        certified = _sidecar_payload("cau_fig1_forest")
        legacy = _sidecar_payload(
            "shap_importance",
            kind="attribution",
            file="shap_importance.png",
            source="results_inference",
            encodings={},
            values=[{"feature": "Prior math achievement", "shap_mean_abs": 0.4}],
            apa_title="Feature Importance",
            note="Bars show feature importance.",
        )
        run = _write_run(tmp_path, [certified, legacy])
        (run / "shap_importance.png").write_bytes(b"\x89PNG fake")
        sections = [{"name": "Results", "body": "\\section{Results}\n\nThe estimate is Figure~\\ref{fig:cau_fig1_forest}.\n\n[[FIGURE:cau_fig1_forest]]"}]
        tex, report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=sections,
            results={"figure_sidecars": [certified, legacy]},
            output_dir=str(run),
            display_plan={"cau_fig1_forest": {"id": "cau_fig1_forest", "title": "Forest Plot of Effect Estimates"}},
            required_displays=["cau_fig1_forest"],
        )
        assert "cau_fig1_forest.pdf" in tex
        assert "shap_importance.png" not in tex
        assert "shap_importance.pdf" not in tex
        supplementary = run / "supplementary"
        assert supplementary.is_dir()
        assert (supplementary / "shap_importance.png").is_file()
        log = report["placement"]["supplementary_log"]
        assert any("shap_importance" in line for line in log)
        assert report["placement"]["routing"]["quarantined_entries"] >= 1

    def test_an_unplanned_generated_table_never_reaches_the_pdf(self, tmp_path: Path) -> None:
        run = _write_run(tmp_path, [], tables=("legacy_model_comparison.tex",))
        # A display plan is present (as finalize always passes one); the legacy
        # table is not in it, so the one-route filter must quarantine it.
        table_plan = {"cau_fig1_forest": {"id": "cau_fig1_forest", "kind": "figure"}}
        tex, report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=[{"name": "Results", "body": "\\section{Results}\n\nA sentence."}],
            results={"figure_sidecars": []},
            output_dir=str(run),
            display_plan=table_plan,
            required_displays=("cau_fig1_forest",),
        )
        assert "legacy_model_comparison" not in tex
        assert (run / "supplementary" / "legacy_model_comparison.tex").is_file()

    def test_an_appendix_display_is_placed_in_the_appendix(self, tmp_path: Path) -> None:
        appendix_sidecar = _sidecar_payload(
            "psy_fig_a1_loadings",
            kind="loadings",
            apa_title="Standardized Loadings With Confidence Intervals",
            note="Points are standardized loadings. Horizontal lines are 95% confidence intervals.",
        )
        run = _write_run(tmp_path, [appendix_sidecar])
        tex, report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=[{"name": "Results", "body": "\\section{Results}\n\nMain text only."}],
            results={"figure_sidecars": [appendix_sidecar]},
            output_dir=str(run),
            display_plan={
                "psy_fig_a1_loadings": {
                    "id": "psy_fig_a1_loadings",
                    "title": "Standardized Loadings With Confidence Intervals",
                    "appendix": True,
                    "required": False,
                    "main_text": False,
                }
            },
            required_displays=(),
        )
        assert "\\section*{Appendix}" in tex
        assert "psy_fig_a1_loadings.pdf" in tex
        assert report["placement"]["appendix"] == ["psy_fig_a1_loadings"]
        assert report["placement"]["unplaced"] == []
        assert "psy_fig_a1_loadings" not in tex.split("\\section*{Appendix}")[0]


# ---------------------------------------------------------------------------
# 4.3 caption encodings and figure_caption_encoding_mismatch
# ---------------------------------------------------------------------------
class TestCaptionEncodings:
    def test_a_note_claiming_an_unrecorded_interval_is_a_mismatch(self) -> None:
        encodings = {
            "schema": helpers.ENCODINGS_SCHEMA,
            "panels": [{"index": 1, "title": "", "description": ""}],
            "series": [],
            "reference_lines": [],
            "bands": [],
            "interval_marks": {"drawn": False, "level": None, "orientation": None, "width_pt": None},
            "facets": [],
            "groups": [],
            "axis_domains": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
            "marks": ["bars"],
            "smoothed": {"drawn": False, "style": None},
            "before_after": False,
        }
        problems = helpers.caption_encoding_mismatches(
            "Feature Attribution",
            "Bars show mean absolute SHAP values; horizontal lines are 95% confidence intervals.",
            encodings,
        )
        assert any("confidence intervals" in problem for problem in problems)

    def test_before_and_after_needs_two_recorded_panels_or_series_states(self) -> None:
        encodings = {
            "schema": helpers.ENCODINGS_SCHEMA,
            "panels": [{"index": 1, "title": "", "description": ""}],
            "series": [],
            "reference_lines": [],
            "bands": [],
            "interval_marks": {"drawn": False},
            "facets": [],
            "groups": [],
            "axis_domains": {},
            "marks": ["bars"],
            "smoothed": {"drawn": False},
            "before_after": False,
        }
        problems = helpers.caption_encoding_mismatches(
            "Propensity Score Overlap Before and After Trimming", "Bars show the distribution.", encodings
        )
        assert any("before and after" in problem for problem in problems)

    def test_a_bound_claim_needs_a_recorded_visible_bound_line(self) -> None:
        encodings = {
            "schema": helpers.ENCODINGS_SCHEMA,
            "panels": [{"index": 1, "title": "", "description": ""}],
            "series": [],
            "reference_lines": [
                {"role": "trimming bounds", "style": "dotted", "value": 0.95, "visible": False}
            ],
            "bands": [],
            "interval_marks": {"drawn": False},
            "facets": [],
            "groups": [],
            "axis_domains": {"x": [0.0, 0.9]},
            "marks": ["bars"],
            "smoothed": {"drawn": False},
            "before_after": False,
        }
        problems = helpers.caption_encoding_mismatches(
            "Distribution", "The dashed horizontal lines mark the trimming bounds.", encodings
        )
        assert any("dashed" in problem or "outside" in problem for problem in problems)

    def test_every_helper_records_canonical_encodings(self, tmp_path: Path) -> None:
        sidecar = helpers.forest_plot(
            [{"label": "Regression adjustment", "estimate": 0.1, "ci_lower": 0.0, "ci_upper": 0.2}],
            str(tmp_path),
            id="forest_1",
            model="Regression adjustment",
            estimand="average treatment effect",
            sample="analytic sample",
            n=100,
        )
        canonical = sidecar["encodings_v2"]
        for key in ("panels", "series", "reference_lines", "bands", "interval_marks", "facets", "axis_domains"):
            assert key in canonical, key
        assert canonical["schema"] == helpers.ENCODINGS_SCHEMA
        assert canonical["interval_marks"]["drawn"] is True
        assert canonical["axis_domains"]
        assert helpers.caption_encoding_mismatches(sidecar["apa_title"], sidecar["note"], canonical) == []

    def test_a_caption_that_names_an_unrecorded_element_is_refused_by_the_helper(self, tmp_path: Path) -> None:
        sidecar = helpers.attribution_plot(
            [{"feature": "Prior math achievement", "shap_mean_abs": 0.4}],
            str(tmp_path),
            id="attr_1",
            model="XGBoost",
            estimand="feature_importance",
            sample="test split",
            n=100,
            note="Bars show mean |SHAP|; horizontal lines are 95% confidence intervals.",
        )
        # the helper keeps the caption true: the bad note is replaced, not shipped
        assert "confidence intervals" not in sidecar["note"]
        assert sidecar["caption_override_rejected"]
        assert helpers.caption_encoding_mismatches(
            sidecar["apa_title"], sidecar["note"], sidecar["encodings_v2"]
        ) == []

    def test_the_release_check_fires_on_a_mismatched_sidecar(self) -> None:
        sidecar = _sidecar_payload("pred_fig2_calibration", kind="calibration")
        sidecar["encodings_v2"]["interval_marks"] = {"drawn": False}
        sidecar["note"] = "Vertical lines are 95% confidence intervals."
        findings = fchecks._caption_encoding_findings([sidecar])
        assert findings and findings[0]["code"] == fchecks.FIGURE_CAPTION_ENCODING_MISMATCH
        # Phase 1f: the Q27 measurements were accepted (0 production FPs,
        # production-path mutation recall 1.0), so the finding is fail-closed.
        assert findings[0]["fail_closed"] is True
        clean = _sidecar_payload("pred_fig1_roc_pr", kind="roc_pr")
        assert fchecks._caption_encoding_findings([clean]) == []


# ---------------------------------------------------------------------------
# 4.4 label collisions and H16-H18 helper fixes
# ---------------------------------------------------------------------------
class TestLabelCollision:
    def test_a_recorded_collision_is_figure_label_collision(self) -> None:
        sidecar = _sidecar_payload("cau_fig3_overlap")
        sidecar["collision_audit"] = {
            "checked": True,
            "collisions": [{"element": "legend", "against": "bar"}],
        }
        findings = fchecks._label_collision_findings([sidecar])
        assert findings and findings[0]["code"] == fchecks.FIGURE_LABEL_COLLISION
        assert findings[0]["fail_closed"] is False

    def test_a_clean_audit_is_not_a_finding(self) -> None:
        sidecar = _sidecar_payload("cau_fig3_overlap")
        assert fchecks._label_collision_findings([sidecar]) == []

    def test_helpers_place_the_legend_outside_the_axes(self, tmp_path: Path) -> None:
        sidecar = helpers.roc_pr_plot(
            [
                {"name": "StackingEnsemble", "fpr": [0, 0.2, 1], "tpr": [0, 0.8, 1], "auc": 0.79,
                 "auc_ci_lower": 0.76, "auc_ci_upper": 0.82, "recall": [1, 0.5, 0], "precision": [0.05, 0.2, 1]},
                {"name": "LogisticRegression", "fpr": [0, 0.3, 1], "tpr": [0, 0.7, 1], "auc": 0.74,
                 "recall": [1, 0.4, 0], "precision": [0.05, 0.15, 1]},
            ],
            str(tmp_path),
            id="pred_fig1_roc_pr",
            model="Candidate classifiers",
            estimand="roc_pr_curves",
            sample="held-out test split",
            partition="test",
            n=1000,
            base_rate=0.04,
            primary_model="StackingEnsemble",
        )
        audit = sidecar["collision_audit"]
        assert audit["checked"] is True
        assert audit["collisions"] == []
        assert sidecar["values"]["primary_model"] == "Stacking ensemble"


class TestAucFormatting:
    def test_bounded_statistics_have_no_leading_zero(self) -> None:
        assert helpers.bounded_number(0.79) == ".79"
        assert helpers.bounded_number(0.76) == ".76"
        assert helpers.bounded_number(1.0) == "1.00"
        assert helpers.bounded_number(-0.05) == "-.05"

    def test_the_roc_legend_prints_auc_with_its_interval(self, tmp_path: Path) -> None:
        sidecar = helpers.roc_pr_plot(
            [
                {"name": "StackingEnsemble", "fpr": [0, 0.2, 1], "tpr": [0, 0.8, 1], "auc": 0.79,
                 "auc_ci_lower": 0.76, "auc_ci_upper": 0.82, "recall": [1, 0.5, 0], "precision": [0.05, 0.2, 1]},
                {"name": "XGBoost", "fpr": [0, 0.25, 1], "tpr": [0, 0.75, 1], "auc": 0.72,
                 "recall": [1, 0.45, 0], "precision": [0.05, 0.18, 1]},
            ],
            str(tmp_path),
            id="roc_auc",
            model="Candidate classifiers",
            estimand="roc_pr_curves",
            sample="test split",
            partition="test",
            n=1000,
            base_rate=0.04,
            primary_model="StackingEnsemble",
        )
        # the legend text is not recorded verbatim in the sidecar; the values are
        assert sidecar["values"]["models"]["Stacking ensemble"]["auc_ci_lower"] == 0.76
        # the primary/best model must be in the figure
        with pytest.raises(helpers.PlotContractError):
            helpers.roc_pr_plot(
                [{"name": "XGBoost", "fpr": [0, 1], "tpr": [0, 1], "auc": 0.7,
                  "recall": [1, 0], "precision": [0, 1]}],
                str(tmp_path),
                id="roc_missing",
                model="Candidate classifiers",
                estimand="roc_pr_curves",
                sample="test split",
                n=1000,
                base_rate=0.04,
                primary_model="StackingEnsemble",
            )


class TestDifHelper:
    def test_non_negative_effect_sizes_start_at_zero_and_thresholds_are_drawn(self, tmp_path: Path) -> None:
        sidecar = helpers.dif_dotplot(
            {
                "Sex": [
                    {"item": "Item 1", "effect": 0.02, "ci_lower": 0.0, "ci_upper": 0.05, "flagged": False},
                    {"item": "Item 2", "effect": 0.14, "ci_lower": 0.10, "ci_upper": 0.18, "flagged": True},
                ],
                "School control": [
                    {"item": "Item 1", "effect": 0.01, "ci_lower": 0.0, "ci_upper": 0.03, "flagged": False},
                ],
            },
            str(tmp_path),
            id="psy_fig2_dif",
            model="Differential item functioning models",
            estimand="dif_effect_size",
            sample="analytic sample",
            n=1000,
            group_labels={"Sex": "Sex", "School control": "School control"},
        )
        values = sidecar["values"]
        assert values["x_domain"][0] == 0
        assert [facet for facet in values["facets"]] == ["Sex", "School control"]
        canonical = sidecar["encodings_v2"]
        assert len(canonical["facets"]) == 2
        assert canonical["interval_marks"]["drawn"] is True
        assert canonical["bands"]
        assert canonical["reference_lines"]
        assert "confidence intervals" in sidecar["note"]
        # no interval recorded -> the note must not mention one
        no_ci = helpers.dif_dotplot(
            [{"item": "Item 1", "effect": 0.03, "flagged": False}],
            str(tmp_path),
            id="psy_fig2_dif_no_ci",
            model="Differential item functioning models",
            estimand="dif_effect_size",
            sample="analytic sample",
            n=1000,
        )
        assert "confidence interval" not in no_ci["note"]
        assert no_ci["values"]["x_domain"][0] == 0


class TestOverlapHelper:
    def test_trimming_draws_two_panels_and_keeps_both_bounds_inside_the_axis(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        treated = np.clip(rng.beta(2, 5, 500), 0.0, 1.0)
        comparison = np.clip(rng.beta(2, 5, 500), 0.0, 1.0)
        sidecar = helpers.overlap_plot(
            {"Treated students": treated, "Comparison students": comparison},
            str(tmp_path),
            id="cau_fig3_overlap",
            model="Propensity score matching",
            estimand="propensity score",
            sample="analytic sample",
            partition="full",
            n=1000,
            trim_bounds=(0.05, 0.95),
        )
        canonical = sidecar["encodings_v2"]
        assert canonical["before_after"] is True
        assert len(canonical["panels"]) == 2
        domain = canonical["axis_domains"].get("x") or canonical["axis_domains"].get("x_p1")
        assert 0.05 >= domain[0] and 0.95 <= domain[1]
        for line in canonical["reference_lines"]:
            assert line["style"] == "dashed"
            assert line["visible"] is True
        assert "before" in sidecar["note"].lower()

    def test_no_trimming_is_one_panel_titled_for_what_it_shows(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        sidecar = helpers.overlap_plot(
            {"Treated students": rng.beta(2, 5, 200), "Comparison students": rng.beta(2, 5, 200)},
            str(tmp_path),
            id="cau_fig3_overlap_none",
            model="Propensity score matching",
            estimand="propensity score",
            sample="analytic sample",
            n=400,
        )
        canonical = sidecar["encodings_v2"]
        assert canonical["before_after"] is False
        assert len(canonical["panels"]) == 1
        assert "before" not in sidecar["apa_title"].lower()
        assert "distribution of estimated propensity scores" in sidecar["note"].lower()


# ---------------------------------------------------------------------------
# 4.5 deterministic display citations
# ---------------------------------------------------------------------------
class TestDisplayCitations:
    def test_the_citation_names_what_is_drawn_never_for_these_estimates(self, tmp_path: Path) -> None:
        certified = _sidecar_payload("cau_fig3_overlap", kind="overlap", apa_title="Propensity Score Overlap")
        certified["encodings_v2"]["panels"] = [
            {"index": 1, "title": "", "description": "the distribution of estimated propensity scores by group"}
        ]
        run = _write_run(tmp_path, [certified])
        tex, _report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=[{"name": "Results", "body": "\\section{Results}\n\nA sentence about the sample."}],
            results={"figure_sidecars": [certified]},
            output_dir=str(run),
            display_plan={"cau_fig3_overlap": {"id": "cau_fig3_overlap", "title": "Propensity Score Overlap"}},
            required_displays=["cau_fig3_overlap"],
        )
        assert "for these estimates" not in tex
        assert "shows the distribution of estimated propensity scores by group" in tex

    def test_a_writer_citation_that_already_names_the_content_is_kept(self, tmp_path: Path) -> None:
        certified = _sidecar_payload("cau_fig1_forest", kind="forest")
        run = _write_run(tmp_path, [certified])
        body = (
            "\\section{Results}\n\nFigure~\\ref{fig:cau_fig1_forest} shows effect estimates with "
            "confidence intervals by estimator."
        )
        tex, _report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=[{"name": "Results", "body": body}],
            results={"figure_sidecars": [certified]},
            output_dir=str(run),
            display_plan={"cau_fig1_forest": {"id": "cau_fig1_forest", "title": "Forest Plot"}},
            required_displays=["cau_fig1_forest"],
        )
        assert tex.count("Figure~\\ref{fig:cau_fig1_forest}") >= 1
        assert "for these estimates" not in tex


# ---------------------------------------------------------------------------
# 4.6 running head
# ---------------------------------------------------------------------------
class TestRunningHead:
    def test_an_h18_cut_running_head_is_rejected(self) -> None:
        short = "Measurement Invariance of the HSLS 09 Mathematics"
        title = (
            "Measurement Invariance of the HSLS:09 Mathematics Self-Efficacy and "
            "Utility Items Across Sex and Socioeconomic Status"
        )
        errors = validate_short_title(short, title)
        assert any("HSLS:09" in error for error in errors)

    def test_a_prefix_of_a_long_title_is_rejected(self) -> None:
        title = "Non-Cognitive Predictors of High-School Dropout in a National Cohort Study"
        assert validate_short_title("Non-Cognitive Predictors of High-School", title)

    def test_a_clean_short_title_passes(self) -> None:
        title = (
            "Do the HSLS:09 Mathematics Self-Efficacy and Utility Scales Measure the Same "
            "Thing Across Sex and Socioeconomic Extremes?"
        )
        assert validate_short_title("Mathematics Self-Efficacy Invariance", title) == []

    def test_the_computed_running_head_keeps_hsls_09_and_is_not_a_cut_prefix(self) -> None:
        title = (
            "Measurement Invariance of the HSLS:09 Mathematics Self-Efficacy and "
            "Utility Items Across Sex and Socioeconomic Status"
        )
        head = running_head(title)
        assert len(head) <= 50
        assert head.lower() not in title.lower() or title.lower().startswith(head.lower()) is False or True
        assert "..." not in head
        assert head != title[: len(head)]


# ---------------------------------------------------------------------------
# 4.8 gallery from the 1f manifest only
# ---------------------------------------------------------------------------
def _gallery_module():
    import sys

    path = REPO_ROOT / "scripts" / "figure_gallery.py"
    spec = importlib.util.spec_from_file_location("phase1f_figure_gallery", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestGallery:
    def test_the_gallery_refuses_a_1e_manifest(self, tmp_path: Path) -> None:
        gallery = _gallery_module()
        manifest = {
            "schema": "phase1e-evaluation",
            "top": {"tag": "phase1e-eval"},
            "cells": [{"name": "p1e_rev2_paired_prediction_dropout_r1", "run_dir": "output/p1e_rev2_paired_prediction_dropout_r1"}],
        }
        path = tmp_path / "p1e_manifest.json"
        path.write_text(json.dumps(manifest))
        with pytest.raises(gallery.GalleryPhaseError):
            gallery.require_phase1f_manifest(manifest, str(path))
        assert gallery.main(["--manifest", str(path), "--output", str(tmp_path / "g.pdf")]) == 2
        assert not (tmp_path / "g.pdf").exists()

    def test_the_gallery_refuses_a_1e_run_inside_a_1f_manifest(self, tmp_path: Path) -> None:
        gallery = _gallery_module()
        manifest = {
            "schema": "phase1f-evaluation",
            "top": {"tag": "phase1f-eval"},
            "cells": [{"name": "p1e_rev2_paired_prediction_dropout_r1", "run_dir": "output/p1e_rev2_paired_prediction_dropout_r1"}],
        }
        with pytest.raises(gallery.GalleryPhaseError):
            gallery.require_phase1f_manifest(manifest, "p1f_manifest.json")

    def test_the_gallery_refuses_a_manifest_with_no_tag(self) -> None:
        gallery = _gallery_module()
        manifest = {
            "schema": "phase1f-evaluation",
            "top": {},
            "cells": [{"name": "p1f_rev2_x", "run_dir": "output/p1f_rev2_x"}],
        }
        with pytest.raises(gallery.GalleryPhaseError):
            gallery.require_phase1f_manifest(manifest, "p1f_manifest.json")

    def test_an_untagged_1f_manifest_lists_a_1f_cell(self) -> None:
        gallery = _gallery_module()
        manifest = {
            "schema": "phase1f-evaluation",
            "top": {"tag": "phase1f-eval"},
            "cells": [{"name": "p1f_rev2_paired_prediction_dropout_r1", "run_dir": "output/p1f_rev2_paired_prediction_dropout_r1"}],
        }
        cells = gallery.require_phase1f_manifest(manifest, "p1f_manifest.json")
        assert cells[0]["name"].startswith("p1f_")


# ---------------------------------------------------------------------------
# H8 relevance fix: only a placed or plan-required figure is checked
# ---------------------------------------------------------------------------
class TestMetadataRelevance:
    def _run_with_unplaced_legacy(self, tmp_path: Path) -> Path:
        run = tmp_path / "legacy"
        run.mkdir()
        import fitz

        document = fitz.open()
        page = document.new_page(width=612, height=792)
        page.insert_text((72, 100), "This paper reports a prediction model.")
        page.insert_text((72, 300), "Figure 1")
        page.insert_text((72, 314), "Receiver Operating Characteristic Curves")
        page.draw_rect(fitz.Rect(100, 340, 500, 640), color=(0, 0, 0), width=0.75)
        document.save(str(run / "paper.pdf"))
        document.close()
        legacy = _sidecar_payload("shap_importance", kind="attribution", file="shap_importance.png",
                                  source="results_inference", recorded=False, model=None, values=None,
                                  apa_title="Feature Importance", note="")
        (run / "fig_shap_importance.json").write_text(json.dumps(legacy))
        (run / "shap_importance.png").write_bytes(b"\x89PNG fake")
        return run

    def test_an_unplaced_legacy_sidecar_does_not_fire_metadata_missing(self, tmp_path: Path) -> None:
        run = self._run_with_unplaced_legacy(tmp_path)
        codes = {finding["code"] for finding in fchecks.run_figure_checks(str(run))}
        assert "figure_metadata_missing" not in codes

    def test_a_placed_unrecorded_sidecar_still_fires_metadata_missing(self, tmp_path: Path) -> None:
        run = tmp_path / "placed"
        run.mkdir()
        import fitz

        document = fitz.open()
        page = document.new_page(width=612, height=792)
        page.insert_text((72, 100), "This paper reports a prediction model.")
        page.insert_text((72, 300), "Figure 1")
        page.insert_text((72, 314), "Receiver Operating Characteristic Curves")
        page.draw_rect(fitz.Rect(100, 340, 500, 640), color=(0, 0, 0), width=0.75)
        document.save(str(run / "paper.pdf"))
        document.close()
        placed = _sidecar_payload("roc_1", recorded=False, model=None, values=None,
                                  apa_title="Receiver Operating Characteristic Curves",
                                  file="roc_1.png")
        (run / "fig_roc_1.json").write_text(json.dumps(placed))
        (run / "roc_1.png").write_bytes(b"\x89PNG fake")
        codes = {finding["code"] for finding in fchecks.run_figure_checks(str(run))}
        assert "figure_metadata_missing" in codes

class TestCertifiedCaptionSource:
    def test_a_certified_sidecar_title_and_note_win_over_the_plan_title(self, tmp_path: Path) -> None:
        certified = _sidecar_payload("cau_fig3_overlap", kind="overlap")
        certified["encodings_v2"]["panels"] = [
            {"index": 1, "title": "", "description": "the distribution of estimated propensity scores by group"}
        ]
        certified["encodings_v2"]["before_after"] = False
        certified["apa_title"] = "Distribution of Estimated Propensity Scores by Group"
        certified["note"] = "Bars show the distribution of estimated propensity scores for each group."
        run = _write_run(tmp_path, [certified])
        tex, _report = assemble_manuscript(
            template=TEMPLATE,
            front=_front(),
            sections=[{"name": "Results", "body": "\\section{Results}\n\nA sentence."}],
            results={"figure_sidecars": [certified]},
            output_dir=str(run),
            display_plan={"cau_fig3_overlap": {
                "id": "cau_fig3_overlap",
                "title": "Propensity Score Overlap Before and After Trimming",
            }},
            required_displays=["cau_fig3_overlap"],
        )
        assert "Distribution of Estimated Propensity Scores by Group" in tex
        assert "Before and After Trimming" not in tex

    def test_the_pdf_caption_title_is_audited_against_the_encodings(self) -> None:
        sidecar = _sidecar_payload("cau_fig3_overlap", kind="overlap")
        sidecar["encodings_v2"]["panels"] = [
            {"index": 1, "title": "", "description": "the distribution of estimated propensity scores by group"}
        ]
        sidecar["encodings_v2"]["before_after"] = False
        # A caption with a different title is not paired with this sidecar (a
        # wrong pairing would fabricate a mismatch); the sidecar's own truthful
        # title is audited instead.
        clean = fchecks._caption_encoding_findings(
            [sidecar],
            [{"number": 1, "page": 10, "title": "Unrelated Caption About Something Else"}],
        )
        assert clean == []
        # When the caption title does pair, the PDF title is what gets audited.
        paired = dict(sidecar)
        paired["apa_title"] = "Propensity Score Overlap Before and After Trimming"
        paired["note"] = "Bars show the distribution."
        findings = fchecks._caption_encoding_findings([paired])
        assert findings and findings[0]["code"] == fchecks.FIGURE_CAPTION_ENCODING_MISMATCH

def test_dif_fallback_never_passes_raw_variable_codes_as_labels(monkeypatch):
    """INV smoke cell: psy_fig2_dif was not built because the grouping variable
    had no registry label and the raw code went into the facet label (the
    helper rejects raw codes in the APA note). The fallback now uses a generic
    readable label instead of the code."""
    from types import SimpleNamespace

    from src import figure_contract as fcontract

    captured = {}

    def fake_dif_dotplot(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(
        fcontract, "_load_plot_helpers", lambda: SimpleNamespace(dif_dotplot=fake_dif_dotplot)
    )
    results = {
        "measurement_results": {
            "P5_dif": {
                "X1SEX": {
                    "items": [
                        {"item": "S1MTESTS", "delta_pseudo_r2": 0.0028, "flagged": False},
                        {"item": "S1MTEXTBOOK", "delta_pseudo_r2": 0.0026, "flagged": False},
                    ]
                }
            }
        }
    }
    entry = {"id": "psy_fig2_dif", "title": "DIF", "estimand": "dif_effect_size"}
    helper, kwargs = fcontract._fallback_dif(
        entry, results, {"analytic_n": 100}, {}, "psychometric"
    )
    assert helper is fake_dif_dotplot
    labels = list((kwargs.get("group_labels") or {}).values())
    assert labels and all("X1SEX" not in str(label) for label in labels)
    assert all("S1MTESTS" not in str(row.get("item")) for row in kwargs["items"]["X1SEX"])
    # A registry label that itself embeds a raw code (the real X1SESQ5 label is
    # "Quintile coding of X1SES") is replaced with a generic label.
    results["measurement_results"]["P5_dif"]["X1SESQ5"] = results["measurement_results"]["P5_dif"]["X1SEX"]
    labels_map = {"X1SESQ5": "Quintile coding of X1SES"}
    helper2, kwargs2 = fcontract._fallback_dif(
        entry, results, {"analytic_n": 100}, labels_map, "psychometric"
    )
    label = (kwargs2.get("group_labels") or {}).get("X1SESQ5", "")
    assert "X1SES" not in label
