"""Certified plotting helpers (Phase 1e section 3.2-3.3).

Every helper must produce a vector PDF drawn at final size with embedded
TrueType fonts, an in-figure minimum font of 8 pt, no raw variable codes and a
*recorded* sidecar. These tests generate one synthetic figure of every kind and
hold those properties; they also pin the helper refusals (raw codes, missing
metadata, too many models/legend entries) and the export_text rule parser.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import plot_helpers as ph

pytest.importorskip("matplotlib")


def _fitz():
    return pytest.importorskip("fitz")


def _pdf_page_text_span_sizes(path: Path) -> tuple[list[float], list[str], list[tuple]]:
    fitz = _fitz()
    doc = fitz.open(str(path))
    try:
        page = doc[0]
        sizes: list[float] = []
        texts: list[str] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if span["text"].strip():
                        sizes.append(float(span["size"]))
                        texts.append(span["text"])
        return sizes, texts, list(page.get_fonts())
    finally:
        doc.close()


def _make_all(out: Path) -> dict[str, dict]:
    rng = np.random.default_rng(42)
    sidecars: dict[str, dict] = {}
    rows = [
        {"label": "Regression adjustment", "estimate": 0.0184, "ci_lower": -0.0002, "ci_upper": 0.0371},
        {"label": "Propensity score matching", "estimate": 0.0029, "ci_lower": -0.0132, "ci_upper": 0.0195},
        {"label": "Inverse probability weighting", "estimate": 0.0125, "ci_lower": -0.0057, "ci_upper": 0.0308},
    ]
    sidecars["cau_fig1_forest"] = ph.forest_plot(
        rows, str(out), id="cau_fig1_forest", model="Regression adjustment",
        estimand="average treatment effect", sample="analytic sample", partition="full", n=6142,
        x_label="Average treatment effect on college attendance (probability points)",
    )
    love_rows = []
    for index, variable in enumerate(
        ["Parental education", "Student's race/ethnicity", "Sex", "Socioeconomic status"]
    ):
        for level_index, level in enumerate(["Level A", "Level B"]):
            love_rows.append(
                {
                    "variable": variable,
                    "level": level,
                    "smd_pre": 0.5 - 0.1 * index + 0.02 * level_index,
                    "smd_post": 0.04 + 0.01 * level_index,
                }
            )
    sidecars["cau_fig2_love"] = ph.love_plot(
        love_rows, str(out), id="cau_fig2_love", model="Propensity score matching",
        estimand="standardized mean difference", sample="analytic sample", partition="full", n=6142,
    )
    group_a = np.clip(rng.beta(2, 3, 400) * 0.9 + 0.1, 0, 1)
    group_b = np.clip(rng.beta(3, 3, 500) * 0.9 + 0.1, 0, 1)
    sidecars["cau_fig3_overlap"] = ph.overlap_plot(
        {"Attended college": group_a, "Did not attend": group_b}, str(out), id="cau_fig3_overlap",
        model="Propensity score matching", estimand="propensity score", sample="analytic sample",
        partition="full", n=int(group_a.size + group_b.size), trim_bounds=(0.05, 0.95),
    )
    bins = [
        {
            "predicted": 0.02 + 0.09 * index,
            "observed": min(0.9, 0.03 + 0.09 * index),
            "n": 300 + index * 10,
            "ci_lower": max(0.0, 0.01 + 0.09 * index),
            "ci_upper": min(1.0, 0.05 + 0.09 * index),
        }
        for index in range(10)
    ]
    sidecars["pred_fig2_calibration"] = ph.calibration_plot(
        bins, str(out), id="pred_fig2_calibration", model="StackingEnsemble",
        estimand="calibration_curve", sample="held-out test split", partition="test", n=3530,
        outcome_label="high school dropout", predictions=rng.beta(1.5, 6, 3530),
        calibration_intercept=0.04, calibration_slope=0.91,
    )
    curves = []
    for name, shift in (
        ("LogisticRegression", 0.0), ("RandomForest", 0.03), ("XGBoost", 0.05), ("StackingEnsemble", 0.06)
    ):
        fpr = np.linspace(0, 1, 200)
        tpr = np.clip(fpr ** (0.35 - shift) if shift else fpr ** 0.35, 0, 1)
        curves.append(
            {
                "name": name, "fpr": fpr, "tpr": tpr, "auc": 0.78 + shift,
                "auc_ci_lower": 0.75 + shift, "auc_ci_upper": 0.81 + shift,
                "recall": np.linspace(0, 1, 200),
                "precision": np.clip(0.12 + 0.5 * (1 - np.linspace(0, 1, 200)), 0, 1),
                "pr_auc": 0.2 + shift, "pr_auc_ci_lower": 0.18, "pr_auc_ci_upper": 0.23,
            }
        )
    sidecars["pred_fig1_roc_pr"] = ph.roc_pr_plot(
        curves, str(out), id="pred_fig1_roc_pr", model="Candidate classifiers",
        estimand="roc_pr_curves", sample="held-out test split", partition="test", n=3530, base_rate=0.043,
    )
    sidecars["pred_fig3_attribution"] = ph.attribution_plot(
        [
            {"feature": "Prior math achievement", "shap_mean_abs": 0.89},
            {"feature": "Socioeconomic status", "shap_mean_abs": 0.54},
            {"feature": "Sex", "shap_mean_abs": 0.12},
        ],
        str(out), id="pred_fig3_attribution", model="XGBoost", estimand="feature_importance",
        sample="held-out test split", partition="test", n=3530,
    )
    theta = np.linspace(-3, 3, 100)
    sidecars["psy_fig1_information"] = ph.psychometric_info_plot(
        [
            {"label": "Full scale", "theta": theta, "information": 4 + theta ** 2},
            {"label": "Utility subscale", "theta": theta, "information": 2 + 0.5 * theta ** 2},
        ],
        str(out), id="psy_fig1_information", model="Graded response model",
        estimand="test_information", sample="analytic sample", partition="full", n=18472,
    )
    sidecars["psy_fig_a1_loadings"] = ph.loadings_dotplot(
        [
            {"item": "Item 1", "loading": 0.72, "ci_lower": 0.69, "ci_upper": 0.75},
            {"item": "Item 2", "loading": 0.65, "ci_lower": 0.62, "ci_upper": 0.68},
        ],
        str(out), id="psy_fig_a1_loadings", model="Ordinal confirmatory factor analysis (WLSMV)",
        estimand="standardized_loading", sample="analytic sample", partition="full", n=18472,
    )
    sidecars["psy_fig2_dif"] = ph.dif_dotplot(
        [
            {"item": "Item 1", "effect": 0.02, "ci_lower": -0.01, "ci_upper": 0.05, "flagged": False},
            {"item": "Item 3", "effect": 0.14, "ci_lower": 0.10, "ci_upper": 0.18, "flagged": True},
        ],
        str(out), id="psy_fig2_dif", model="Differential item functioning models",
        estimand="dif_effect_size", sample="analytic sample", partition="full", n=18472,
    )
    sidecars["itr_fig1_policy_values"] = ph.policy_values_plot(
        [
            {"label": "Learned rule", "value": 0.774},
            {"label": "Treat all", "value": 0.779, "ci_lower": 0.771, "ci_upper": 0.788},
            {"label": "Treat none", "value": 0.767, "ci_lower": 0.758, "ci_upper": 0.776},
        ],
        str(out), id="itr_fig1_policy_values", model="Doubly robust policy learning",
        estimand="policy_value", sample="evaluation sample", partition="test", n=12960,
        x_label="Estimated policy value (probability of college attendance)",
    )
    tree = {
        "feature": "Prior math achievement",
        "threshold": 51.51,
        "unit_label": "points",
        "left": {"leaf": True, "action": "Prioritize", "value": 0.77, "n": 9333},
        "right": {
            "feature": "Socioeconomic status",
            "threshold": 0.0,
            "left": {"leaf": True, "action": "Prioritize", "value": 0.78, "n": 2400},
            "right": {"leaf": True, "action": "Do not prioritize", "value": 0.75, "n": 1227},
        },
    }
    sidecars["itr_fig2_policy_tree"] = ph.policy_tree_plot(
        tree, str(out), id="itr_fig2_policy_tree", model="Doubly robust policy learning",
        estimand="policy_rule", sample="training sample", partition="train", n=12960,
    )
    panels = []
    for feature in ("Prior math achievement", "Socioeconomic status", "Parental education"):
        grid = np.linspace(0, 1, 50)
        panels.append(
            {
                "feature": feature, "x": grid, "y": 0.4 + 0.2 * grid,
                "rug": rng.random(120), "x_label": "Standardized score",
            }
        )
    sidecars["pred_fig_a2_pdp"] = ph.partial_dependence_plot(
        panels, str(out), id="pred_fig_a2_pdp", model="XGBoost", estimand="partial_dependence",
        sample="held-out test split", partition="test", n=3530,
        y_label="Predicted probability of high school dropout",
    )
    return sidecars


@pytest.fixture(scope="module")
def figures(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, dict]]:
    out = tmp_path_factory.mktemp("phase1e_figures")
    return out, _make_all(out)


class TestOutputContract:
    def test_one_pdf_and_one_sidecar_per_figure(self, figures: tuple[Path, dict[str, dict]]) -> None:
        out, sidecars = figures
        for display_id, sidecar in sidecars.items():
            assert (out / f"{display_id}.pdf").is_file(), display_id
            assert (out / f"fig_{display_id}.json").is_file(), display_id
            assert sidecar["file"] == f"{display_id}.pdf"
            assert sidecar["sidecar"] == f"fig_{display_id}.json"
            assert sidecar["id"] == display_id

    def test_every_sidecar_is_recorded(self, figures: tuple[Path, dict[str, dict]]) -> None:
        _out, sidecars = figures
        for display_id, sidecar in sidecars.items():
            assert sidecar["recorded"] is True, display_id
            for key in ("model", "estimand", "n", "values", "sample"):
                assert sidecar[key] is not None, (display_id, key)
            assert sidecar["tick_labels"], display_id
            assert sidecar["apa_title"], display_id
            assert sidecar["caption"], display_id
            assert sidecar["source"] == "plot_helpers"

    def test_pdf_is_drawn_at_apa_final_size(self, figures: tuple[Path, dict[str, dict]]) -> None:
        fitz = _fitz()
        out, _sidecars = figures
        for path in sorted(out.glob("*.pdf")):
            doc = fitz.open(str(path))
            try:
                page = doc[0]
                width_in = page.rect.width / 72.0
                height_in = page.rect.height / 72.0
                assert min(abs(width_in - allowed) for allowed in (6.5, 4.5, 3.25)) < 0.01, path.name
                assert height_in <= 7.01, path.name
            finally:
                doc.close()

    def test_true_type_fonts_are_embedded(self, figures: tuple[Path, dict[str, dict]]) -> None:
        out, _sidecars = figures
        for path in sorted(out.glob("*.pdf")):
            _sizes, _texts, fonts = _pdf_page_text_span_sizes(path)
            assert fonts, path.name
            for font in fonts:
                extension = str(font[1]).lower()
                assert extension in ("ttf", "otf", "n/a"), (path.name, font)

    def test_smallest_font_inside_a_figure_is_at_least_8pt(
        self, figures: tuple[Path, dict[str, dict]]
    ) -> None:
        out, _sidecars = figures
        for path in sorted(out.glob("*.pdf")):
            sizes, _texts, _fonts = _pdf_page_text_span_sizes(path)
            assert sizes, path.name
            assert min(sizes) >= ph.MIN_FONT_PT - 0.01, (path.name, min(sizes))

    def test_no_raw_variable_codes_are_drawn(self, figures: tuple[Path, dict[str, dict]]) -> None:
        out, _sidecars = figures
        for path in sorted(out.glob("*.pdf")):
            _sizes, texts, _fonts = _pdf_page_text_span_sizes(path)
            for text in texts:
                assert not ph.looks_like_raw_code(text), (path.name, text)

    def test_the_apa_title_is_not_drawn_inside_the_figure(
        self, figures: tuple[Path, dict[str, dict]]
    ) -> None:
        out, sidecars = figures
        for display_id in ("pred_fig1_roc_pr", "pred_fig3_attribution", "cau_fig1_forest"):
            _sizes, texts, _fonts = _pdf_page_text_span_sizes(out / f"{display_id}.pdf")
            joined = " ".join(texts)
            assert sidecars[display_id]["apa_title"] not in joined

    def test_dense_marks_are_rasterized_inside_the_pdf(
        self, figures: tuple[Path, dict[str, dict]]
    ) -> None:
        fitz = _fitz()
        out, _sidecars = figures
        for display_id in ("cau_fig3_overlap", "pred_fig2_calibration", "pred_fig1_roc_pr"):
            doc = fitz.open(str(out / f"{display_id}.pdf"))
            try:
                assert doc[0].get_images(full=True), display_id
            finally:
                doc.close()
        doc = fitz.open(str(out / "cau_fig1_forest.pdf"))
        try:
            assert not doc[0].get_images(full=True), "a pure vector figure should not rasterize"
        finally:
            doc.close()

    def test_axis_labels_state_quantity_and_unit(self, figures: tuple[Path, dict[str, dict]]) -> None:
        _out, sidecars = figures
        assert "log-odds" in sidecars["pred_fig3_attribution"]["encodings"]["units"]
        assert "Predicted probability of" in sidecars["pred_fig_a2_pdp"]["y_label"]
        # the x/y labels are part of the recorded contract for grouped displays
        assert sidecars["cau_fig1_forest"]["values"][0]["label"] == "Regression adjustment"
        assert sidecars["psy_fig1_information"]["encodings"]["axis"] == "test information"

    def test_policy_values_accept_a_missing_interval_without_inventing_one(
        self, figures: tuple[Path, dict[str, dict]]
    ) -> None:
        sidecar = figures[1]["itr_fig1_policy_values"]
        learned = next(row for row in sidecar["values"] if row["label"] == "Learned rule")
        assert learned["ci_lower"] is None and learned["ci_upper"] is None
        assert "recorded no confidence interval" in sidecar["note"]


class TestFixedEncodings:
    def test_known_models_keep_their_encoding_across_calls(self) -> None:
        first = ph.model_encoding("StackingEnsemble")
        second = ph.model_encoding("StackingEnsemble")
        assert first == second
        assert first["display_name"] == "Stacking ensemble"

    def test_display_names_are_written_out(self) -> None:
        assert ph.display_model_name("LogisticRegression") == "Logistic regression"
        assert ph.display_model_name("RandomForest") == "Random forest"
        assert ph.display_model_name("MLP") == "Multilayer perceptron"

    def test_unknown_models_get_a_stable_encoding(self) -> None:
        assert ph.model_encoding("CustomNet") == ph.model_encoding("CustomNet")

    def test_okabe_ito_palette_is_used(self) -> None:
        assert set(ph.PALETTE_ORDER) <= set(ph.OKABE_ITO)
        encoding = ph.model_encoding("XGBoost")
        assert encoding["color"] in ph.OKABE_ITO.values()
        assert encoding["linestyle"] in ph.LINESTYLES


class TestRefusals:
    def test_a_raw_variable_code_label_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ph.PlotContractError):
            ph.forest_plot(
                [{"label": "X1PAREDU", "estimate": 0.1, "ci_lower": 0.0, "ci_upper": 0.2}],
                str(tmp_path), id="bad", model="Regression adjustment",
                estimand="average treatment effect", sample="analytic sample", n=100,
            )

    def test_a_class_name_legend_is_written_out_not_refused(self, tmp_path: Path) -> None:
        sidecar = ph.attribution_plot(
            [{"feature": "Prior math achievement", "shap_mean_abs": 0.4}],
            str(tmp_path), id="attr", model="StackingEnsemble",
            estimand="feature_importance", sample="test split", n=100,
        )
        assert sidecar["model"] == "Stacking ensemble"
        assert sidecar["model_key"] == "StackingEnsemble"

    def test_missing_metadata_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ph.PlotContractError):
            ph.attribution_plot(
                [{"feature": "Prior math achievement", "shap_mean_abs": 0.4}],
                str(tmp_path), id="attr", model=None, estimand="feature_importance",
                sample="test split", n=100,
            )

    def test_five_roc_models_are_drawn_and_six_trim_to_the_legend_cap(self, tmp_path: Path) -> None:
        """Phase 1i round 1: the five-model battery is drawn (legend cap = 5).

        The old helper refused five curves outright, so the generated retry
        dropped results.best_model (paired round-1: figure_missing_selected_model).
        Five is allowed; a sixth is trimmed while the named primary is kept, and
        a primary that is not among the curves is still refused.
        """
        def _curves(count: int) -> list:
            return [
                {
                    "name": f"Model{index}", "fpr": [0, 1], "tpr": [0, 1],
                    "auc": 0.7 + 0.01 * index,
                    "recall": [0, 1], "precision": [1, 0],
                }
                for index in range(count)
            ]

        five = ph.roc_pr_plot(
            _curves(5), str(tmp_path), id="roc_five", model="Candidate classifiers",
            estimand="roc_curves", sample="test split", n=100, base_rate=0.1,
        )
        assert len(five["models"]) == 5
        six = ph.roc_pr_plot(
            _curves(6), str(tmp_path), id="roc_six", model="Candidate classifiers",
            estimand="roc_curves", sample="test split", n=100, base_rate=0.1,
            primary_model="Model5",
        )
        assert len(six["models"]) == 5
        assert six["values"]["primary_model"] in six["models"]
        with pytest.raises(ph.PlotContractError, match="not in the plotted curves"):
            ph.roc_pr_plot(
                _curves(3), str(tmp_path), id="roc_missing_primary",
                model="Candidate classifiers", estimand="roc_curves",
                sample="test split", n=100, base_rate=0.1,
                primary_model="StackingEnsemble",
            )

    def test_more_than_five_psychometric_curves_are_refused(self, tmp_path: Path) -> None:
        theta = np.linspace(-3, 3, 20)
        curves = [
            {"label": f"Scale {index}", "theta": theta, "information": np.abs(theta) + index}
            for index in range(6)
        ]
        with pytest.raises(ph.PlotContractError):
            ph.psychometric_info_plot(
                curves, str(tmp_path), id="info", model="Graded response model",
                estimand="test_information", sample="analytic sample", n=100,
            )

    def test_a_non_apa_width_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ph.PlotContractError):
            ph.attribution_plot(
                [{"feature": "Prior math achievement", "shap_mean_abs": 0.4}],
                str(tmp_path), id="attr", model="XGBoost", estimand="feature_importance",
                sample="test split", n=100, width=5.0,
            )


class TestPolicyRuleParser:
    TEXT = (
        "|--- X1TXMTSCOR <= 51.51\n"
        "|   |--- X1TXMTSCOR <= 50.92\n"
        "|   |   |--- class: 1\n"
        "|   |--- X1TXMTSCOR >  50.92\n"
        "|   |   |--- class: 1\n"
        "|--- X1TXMTSCOR >  51.51\n"
        "|   |--- X1TXMTSCOR <= 59.25\n"
        "|   |   |--- class: 0\n"
        "|   |--- X1TXMTSCOR >  59.25\n"
        "|   |   |--- class: 1\n"
    )

    def test_it_rebuilds_the_nested_rule(self) -> None:
        rule = ph.policy_rule_from_text(
            self.TEXT, feature_labels={"X1TXMTSCOR": "Prior math achievement"}, unit_label="points"
        )
        assert rule["feature"] == "Prior math achievement"
        assert rule["threshold"] == pytest.approx(51.51)
        assert rule["left"]["threshold"] == pytest.approx(50.92)
        assert rule["left"]["left"]["action"] == "Prioritize"
        assert rule["right"]["left"]["action"] == "Do not prioritize"
        assert rule["right"]["right"]["action"] == "Prioritize"

    def test_an_unmapped_raw_feature_is_refused(self) -> None:
        with pytest.raises(ph.PlotContractError):
            ph.policy_rule_from_text(self.TEXT)

    def test_it_round_trips_through_policy_tree_plot(self, tmp_path: Path) -> None:
        rule = ph.policy_rule_from_text(
            self.TEXT, feature_labels={"X1TXMTSCOR": "Prior math achievement"}
        )
        sidecar = ph.policy_tree_plot(
            rule, str(tmp_path), id="tree", model="Doubly robust policy learning",
            estimand="policy_rule", sample="training sample", partition="train", n=100,
        )
        assert sidecar["recorded"] is True
        assert (tmp_path / "tree.pdf").is_file()
