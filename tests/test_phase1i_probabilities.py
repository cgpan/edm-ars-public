"""Phase 1i I25: the probability-scale fixtures the paper interprets.

PHASE1I section 4.4 (K24):
* the model that is calibrated is the model the paper interprets (the tuned
  XGBoost), with its own out-of-fold predictions, and calibration.model names
  it;
* every probability-scale number and calibration figure uses the calibrated
  values, and a raw value appears only labelled raw;
* tables print the calibrated Brier with the base-rate Brier beside it;
* fixtures: paired (Table 2, Figure 3) and ho_pred (Table 3, Figure 2) rebuilt
  from the recorded r2 cells own artifacts.

The tests rebuild the calibration block through the PRODUCTION helper
(analysis_helpers.calibrated_probability_pipeline) from each recorded cell
train_X/train_y/test_X/test_y CSVs and the recorded tuning parameters, then
rebuild the paper table (tables.write_apa_tables) and the calibration figure
(figure_contract.generate_missing_displays, the host-side fallback) from the
patched recorded results. The recorded pre-fix blocks are kept as the
negative fixture: paired calibrated a default XGBoost (AUC .738) and no cell
named its model.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import analysis_helpers as ah  # noqa: E402
from src import figure_contract, tables  # noqa: E402

PAIRED = ROOT / "output" / "p1h_smoke_r2_paired_prediction_dropout_r1"
HO_PRED = ROOT / "output" / "p1h_smoke_r2_ho_pred_college_application_r1"

CELLS = {"paired": PAIRED, "ho_pred": HO_PRED}

#: The Phase 1i round-1 cells. These are the recorded ROUND-1 artifacts the
#: round-1 fix pass is judged on: the calibration_block_confusion cell
#: (ho_pred), the paired attribution cell, and the psy_hsls DIF cell.
ROUND1_DIR = ROOT / "output"
ROUND1 = {
    "ho_pred": ROUND1_DIR / "p1i_smoke_r1_ho_pred_college_application_r1",
    "paired": ROUND1_DIR / "p1i_smoke_r1_paired_prediction_dropout_r1",
    "psy_hsls": ROUND1_DIR / "p1i_smoke_r1_psy_hsls_matheff_invariance_r1",
}


def _cell(name: str) -> Path:
    path = CELLS[name]
    if not path.is_dir() or not (path / "train_X.csv").is_file():
        pytest.skip("the recorded r2 cell is absent: " + str(path))
    return path


def _recorded(cell: Path) -> tuple[dict, dict, dict]:
    return (
        json.loads((cell / "results.json").read_text(encoding="utf-8")),
        json.loads((cell / "data_report.json").read_text(encoding="utf-8")),
        json.loads((cell / "research_spec.json").read_text(encoding="utf-8")),
    )


def _tuned_factory(results: dict, model: str = "XGBoost"):
    """The interpreted tuned model: recorded best_params + parity parameters."""
    from xgboost import XGBClassifier

    best = (results.get("tuning_info") or {}).get(model, {}).get("best_params") or {}
    parity = ((results.get("imbalance_handling") or {}).get("models") or {}).get(model, {}).get("params") or {}
    kwargs = dict(random_state=42, eval_metric="logloss", n_jobs=1, **best, **parity)
    return lambda: XGBClassifier(**kwargs)


def _load_matrices(cell: Path):
    train_X = pd.read_csv(cell / "train_X.csv")
    train_y = pd.read_csv(cell / "train_y.csv").iloc[:, 0].to_numpy()
    test_X = pd.read_csv(cell / "test_X.csv")
    test_y = pd.read_csv(cell / "test_y.csv").iloc[:, 0].to_numpy()
    return train_X, train_y, test_X, test_y


def _build_block(name: str) -> dict:
    cell = _cell(name)
    results, _data_report, _spec = _recorded(cell)
    train_X, train_y, test_X, test_y = _load_matrices(cell)
    return ah.calibrated_probability_pipeline(
        _tuned_factory(results),
        train_X,
        train_y,
        test_X,
        test_y,
        n_splits=3,
        method="platt",
        model_name="XGBoost",
    )


@pytest.fixture(scope="module")
def paired_block() -> dict:
    return _build_block("paired")


@pytest.fixture(scope="module")
def ho_pred_block() -> dict:
    return _build_block("ho_pred")


def _patched_results(name: str, block: dict) -> dict:
    results, _data_report, _spec = _recorded(_cell(name))
    patched = json.loads(json.dumps(results, default=str))
    patched["calibration"] = block["calibration_record"]
    patched["probability_calibration"] = block
    patched["discrimination"] = block["discrimination"]
    patched["decision_threshold"] = block["threshold"]
    return patched


# ---------------------------------------------------------------------------
# The calibrated block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["paired", "ho_pred"])
def test_the_calibrated_block_names_the_interpreted_model(name: str, paired_block, ho_pred_block) -> None:
    block = paired_block if name == "paired" else ho_pred_block
    record = block["calibration_record"]
    assert record["model"] == "XGBoost"
    assert record["calibration_source"] == "calibrated_out_of_fold"
    assert record["prediction_scale"] == "calibrated"
    # The interpreted model (recorded all_models row) is what was calibrated:
    # the raw/calibrated AUCs are the tuned XGBoost discrimination, not a
    # fresh default model.
    results, _data_report, _spec = _recorded(_cell(name))
    interpreted_auc = float(results["all_models"]["XGBoost"]["auc"])
    assert block["discrimination"]["auc_raw"] == pytest.approx(interpreted_auc, abs=0.01)
    assert block["discrimination"]["auc_calibrated"] == block["discrimination"]["auc_raw"]
    assert block["discrimination"]["auc_raw"] > 0.79


@pytest.mark.parametrize("name", ["paired", "ho_pred"])
def test_calibrated_scale_values_are_the_recorded_top_level_numbers(
    name: str, paired_block, ho_pred_block
) -> None:
    block = paired_block if name == "paired" else ho_pred_block
    record = block["calibration_record"]
    # The record legacy keys are the calibrated numbers, not the raw ones.
    assert record["brier"] == record["calibrated"]["brier"]
    assert record["brier_base_rate"] == record["calibrated"]["brier_base_rate"]
    assert record["brier_base_rate"] > 0
    assert record["brier"] < record["raw"]["brier"]
    # The raw sub-block is labelled raw and carries its own bins.
    assert record["raw"]["prediction_scale"] == "raw"
    assert record["raw"]["bins"]
    assert record["bins"]
    calibrated_bins = record["bins"]
    raw_bins = record["raw"]["bins"]
    assert len(calibrated_bins) == record["n_bins"] == 10
    assert len(record["bin_edges"]) == len(calibrated_bins) + 1
    for row in calibrated_bins:
        assert set(row) == {"predicted", "observed", "n", "ci_lower", "ci_upper"}
        assert 0.0 <= row["predicted"] <= 1.0
        assert row["ci_lower"] <= row["observed"] <= row["ci_upper"]
    # The calibrated bins are on the calibrated scale: their weighted |gap| is
    # far below the raw bins' (the recorded pre-fix defect plotted the raw
    # bins, ECE .258 / .10).
    def weighted_gap(bins) -> float:
        total = sum(row["n"] for row in bins)
        return sum(row["n"] * abs(row["observed"] - row["predicted"]) for row in bins) / total

    assert weighted_gap(calibrated_bins) < 0.02
    assert weighted_gap(calibrated_bins) < weighted_gap(raw_bins) / 3.0


def test_a_fresh_default_model_is_not_what_gets_calibrated(paired_block) -> None:
    """K24: paired calibrated a default, untuned XGBoost (AUC .738) instead of
    the tuned model the paper interprets (.808). The interpreted model is
    measurably better; the block must carry the interpreted one."""
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score

    cell = _cell("paired")
    results, _data_report, _spec = _recorded(cell)
    train_X, train_y, test_X, test_y = _load_matrices(cell)
    parity = ((results.get("imbalance_handling") or {}).get("models") or {}).get("XGBoost", {}).get("params") or {}
    default_model = XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1, **parity)
    default_model.fit(train_X, train_y)
    default_auc = float(roc_auc_score(test_y, default_model.predict_proba(test_X)[:, 1]))
    calibrated_auc = paired_block["discrimination"]["auc_calibrated"]
    assert default_auc < 0.78, default_auc
    assert calibrated_auc > default_auc + 0.05


# ---------------------------------------------------------------------------
# Table fixtures: paired Table 2, ho_pred Table 3 (model performance)
# ---------------------------------------------------------------------------


def _model_performance_record(name: str, block: dict, tmp_path: Path) -> dict:
    cell = _cell(name)
    results, data_report, spec = _recorded(cell)
    patched = _patched_results(name, block)
    run_dir = tmp_path / (name + "_tables")
    run_dir.mkdir(parents=True, exist_ok=True)
    tables.write_apa_tables(spec, patched, str(run_dir), data_report=data_report)
    return json.loads(
        (run_dir / "tables" / "pred_tab2_model_performance.json").read_text(encoding="utf-8")
    )


def _cell_text(row: list, header: list, column: str) -> str:
    index = header.index(column)
    cell = row[index]
    return cell["text"] if isinstance(cell, dict) else str(cell)


@pytest.mark.parametrize(
    "name,block_fixture,table",
    [
        ("paired", "paired_block", "Table 2"),
        ("ho_pred", "ho_pred_block", "Table 3"),
    ],
)
def test_the_model_performance_table_prints_the_calibrated_brier_with_the_base_rate_beside_it(
    name: str, block_fixture: str, table: str, request, tmp_path: Path
) -> None:
    block = request.getfixturevalue(block_fixture)
    record = _model_performance_record(name, block, tmp_path)
    header = record["header"]
    assert "Brier (calibrated)" in header, header
    assert "Base-rate Brier" in header, header
    assert "Brier (raw)" in header, header
    assert "Brier" not in header  # no unlabelled Brier column survives
    results = _patched_results(name, block)
    calibration = results["calibration"]
    row = next(
        row for row in record["rows"] if "XGBoost" in _cell_text(row, header, "Model")
    )
    assert _cell_text(row, header, "Brier (calibrated)") == tables._apa_number(
        calibration["brier"], bounded=True
    )
    assert _cell_text(row, header, "Base-rate Brier") == tables._apa_number(
        calibration["brier_base_rate"], bounded=True
    )
    raw_row = results["all_models"]["XGBoost"]
    assert _cell_text(row, header, "Brier (raw)") == tables._apa_number(
        raw_row.get("brier", raw_row.get("brier_score")), bounded=True
    )
    assert _cell_text(row, header, "Brier (calibrated)") != _cell_text(row, header, "Brier (raw)")
    notes = " ".join(record["notes"])
    assert "calibrated probability scale" in notes
    assert "labelled raw" in notes


# ---------------------------------------------------------------------------
# Figure fixtures: paired Figure 3, ho_pred Figure 2 (calibration)
# ---------------------------------------------------------------------------


def _rebuilt_calibration_figure(name: str, block: dict, tmp_path: Path) -> dict:
    cell = _cell(name)
    results, data_report, spec = _recorded(cell)
    patched = _patched_results(name, block)
    run_dir = tmp_path / (name + "_figure")
    run_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("data_report.json", "results.json", "research_spec.json"):
        shutil.copy(cell / filename, run_dir / filename)
    outcomes = figure_contract.generate_missing_displays(spec, patched, str(run_dir))
    outcome = next(item for item in outcomes if item["id"] == "pred_fig2_calibration")
    assert outcome["generated"] is True, outcome
    assert (run_dir / "pred_fig2_calibration.pdf").is_file()
    return json.loads(
        (run_dir / "fig_pred_fig2_calibration.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "name,block_fixture,figure",
    [
        ("paired", "paired_block", "Figure 3"),
        ("ho_pred", "ho_pred_block", "Figure 2"),
    ],
)
def test_the_calibration_figure_plots_the_calibrated_probabilities(
    name: str, block_fixture: str, figure: str, request, tmp_path: Path
) -> None:
    block = request.getfixturevalue(block_fixture)
    sidecar = _rebuilt_calibration_figure(name, block, tmp_path)
    assert sidecar.get("prediction_scale") == "calibrated"
    plotted = [(row["predicted"], row["observed"], row["n"]) for row in sidecar["values"]]
    expected = [
        (row["predicted"], row["observed"], row["n"])
        for row in block["calibration_record"]["bins"]
    ]
    assert len(plotted) == len(expected)
    for got, want in zip(plotted, expected):
        assert got[0] == pytest.approx(want[0], abs=1e-9)
        assert got[1] == pytest.approx(want[1], abs=1e-9)
        assert got[2] == want[2]
    # The plotted predicted values are the calibrated scale, not the raw one
    # (the two bin sets differ row for row; the calibrated one is the record).
    raw_predicted = [
        row["predicted"] for row in block["calibration_record"]["raw"]["bins"]
    ]
    assert [row[0] for row in plotted] != raw_predicted
    caption = sidecar.get("caption_plain") or sidecar.get("caption") or ""
    assert "calibrated" not in caption.lower() or "Calibration of the predicted probabilities" in caption


def test_a_raw_only_calibration_figure_is_labelled_raw(tmp_path: Path) -> None:
    from src import plot_helpers

    bins = [
        {"predicted": 0.1, "observed": 0.2, "n": 100, "ci_lower": 0.12, "ci_upper": 0.3},
        {"predicted": 0.4, "observed": 0.3, "n": 100, "ci_lower": 0.21, "ci_upper": 0.4},
        {"predicted": 0.8, "observed": 0.7, "n": 100, "ci_lower": 0.6, "ci_upper": 0.79},
    ]
    sidecar = plot_helpers.calibration_plot(
        bins,
        str(tmp_path),
        id="pred_fig2_calibration",
        model="XGBoost",
        estimand="calibration_curve",
        sample="test",
        n=300,
        prediction_scale="raw",
    )
    assert sidecar.get("prediction_scale") == "raw"
    caption = (sidecar.get("caption_plain") or sidecar.get("caption") or "").lower()
    assert "raw (uncalibrated)" in caption

# ---------------------------------------------------------------------------
# Round-1 fix pass: the canonical calibration block (Critic issue)
# ---------------------------------------------------------------------------


def _round1_cell(name: str) -> Path:
    path = ROUND1[name]
    if not path.is_dir() or not (path / "results.json").is_file():
        pytest.skip("the recorded round-1 cell is absent: " + str(path))
    return path


def _round1_artifacts(name: str) -> tuple[dict, dict, dict]:
    cell = _round1_cell(name)
    return (
        json.loads((cell / "results.json").read_text(encoding="utf-8")),
        json.loads((cell / "data_report.json").read_text(encoding="utf-8")),
        json.loads((cell / "research_spec.json").read_text(encoding="utf-8")),
    )


def _pre_fix_probability_shape(results: dict) -> dict:
    """The recorded round-1 ho_pred pre-fix shape, built from the cell data.

    The Critic read results.calibration as the RAW block (brier .1825,
    model null) while the calibrated block sat under
    results.probability_calibration.calibration_record (brier .0921, model
    XGBoost). The recorded results.json carries both blocks; this rewinds the
    canonical key to the recorded raw block, keeping every number recorded by
    the cell (no invented values).
    """
    patched = json.loads(json.dumps(results))
    calibrated = (patched.get("probability_calibration") or {}).get("calibration_record")
    assert isinstance(calibrated, dict), "the round-1 cell records no calibrated block"
    recorded_raw = (patched.get("calibration") or {}).get("raw")
    assert isinstance(recorded_raw, dict), "the round-1 cell records no raw block"
    raw = dict(recorded_raw)
    raw.pop("calibration_source", None)
    raw["prediction_scale"] = "raw"
    raw["model"] = None
    patched["calibration"] = raw
    return patched


@pytest.mark.parametrize("name", ["ho_pred", "paired"])
def test_round1_canonical_calibration_is_promoted_from_the_recorded_blocks(name: str) -> None:
    results, _data_report, _spec = _round1_artifacts(name)
    recorded_calibrated = json.loads(json.dumps(
        (results.get("probability_calibration") or {})["calibration_record"]
    ))
    patched = _pre_fix_probability_shape(results)
    raw_before = patched["calibration"]["brier"]
    promoted = ah.ensure_canonical_calibration(patched)
    canonical = promoted["calibration"]
    # The canonical key is the CALIBRATED block of the interpreted model.
    assert canonical["prediction_scale"] == "calibrated"
    assert canonical["model"] == recorded_calibrated["model"]
    assert canonical["model"], "calibration.model must name the interpreted model"
    assert canonical["brier"] == pytest.approx(recorded_calibrated["brier"], abs=1e-12)
    assert canonical["brier_base_rate"] == pytest.approx(
        recorded_calibrated["brier_base_rate"], abs=1e-12
    )
    assert canonical["brier_skill_score"] == pytest.approx(
        recorded_calibrated["brier_skill_score"], abs=1e-12
    )
    assert canonical["bins"] == recorded_calibrated["bins"]
    # The old canonical block is retained under .raw, labelled raw.
    assert canonical["raw"]["prediction_scale"] == "raw"
    assert canonical["raw"]["brier"] == pytest.approx(raw_before, abs=1e-12)
    assert canonical["raw"].get("model") is None
    # Idempotent: a second promotion is a no-op (finalize calls it again).
    stable = json.dumps(promoted, sort_keys=True)
    ah.ensure_canonical_calibration(promoted)
    assert json.dumps(promoted, sort_keys=True) == stable


@pytest.mark.parametrize("name", ["ho_pred", "paired"])
def test_round1_calibration_figure_reads_the_calibrated_bins(name: str, tmp_path: Path) -> None:
    results, data_report, _spec = _round1_artifacts(name)
    recorded_calibrated = (results.get("probability_calibration") or {})["calibration_record"]
    patched = _pre_fix_probability_shape(results)
    entry = {"id": "pred_fig2_calibration", "kind": "figure",
             "title": "Calibration of Predicted Probabilities",
             "sample": "held-out test split"}
    helper, kwargs = figure_contract._fallback_calibration(
        entry, patched, data_report, {}, "prediction"
    )
    kwargs = dict(kwargs)
    kwargs["out_dir"] = str(tmp_path)
    sidecar = helper(**kwargs)
    assert sidecar.get("prediction_scale") == "calibrated"
    plotted = [row["predicted"] for row in sidecar["values"]]
    expected = [row["predicted"] for row in recorded_calibrated["bins"]]
    assert plotted == pytest.approx(expected, abs=1e-9)


def _round1_registry_labels() -> dict:
    import yaml

    registry = yaml.safe_load(
        (ROOT / "data_registry" / "datasets" / "hsls09_public.yaml").read_text(encoding="utf-8")
    )
    labels: dict = {}
    _figure_contract_iter_variable_entries(registry.get("variables") or {}, labels)
    return labels


def _figure_contract_iter_variable_entries(node, labels: dict) -> None:
    if isinstance(node, list):
        for item in node:
            _figure_contract_iter_variable_entries(item, labels)
    elif isinstance(node, dict):
        name = node.get("name")
        if isinstance(name, str) and name:
            label = node.get("label")
            if isinstance(label, str) and label.strip():
                labels[name] = label.strip()
        else:
            for value in node.values():
                _figure_contract_iter_variable_entries(value, labels)


def test_round1_attribution_fallback_discloses_sample_and_partition() -> None:
    results, data_report, _spec = _round1_artifacts("ho_pred")
    entry = {"id": "pred_fig3_attribution", "kind": "figure",
             "title": "Feature Attribution"}
    _helper, kwargs = figure_contract._fallback_attribution(
        entry, results, data_report, _round1_registry_labels(), "prediction"
    )
    assert kwargs["n"] == int(results["shap_sample_n"]) == 1000
    assert kwargs["partition_n"] == int(results["calibration"]["n"])


def test_round1_attribution_fallback_uses_recorded_shap_subsample_for_paired() -> None:
    results, data_report, _spec = _round1_artifacts("paired")
    # The recorded paired attribution sidecar computed SHAP on 1,000 rows of
    # the 3,477-row test partition; the results record must carry that
    # subsample (the round-1 generated code wrote the partition size here, so
    # the fix-pass record is the corrected value, not the buggy echo).
    recorded_sidecar = json.loads(
        (_round1_cell("paired") / "fig_pred_fig3_attribution.json").read_text(encoding="utf-8")
    )
    shap_n = int(recorded_sidecar["n"])
    assert shap_n == 1000
    results["shap_sample_n"] = shap_n
    entry = {"id": "pred_fig3_attribution", "kind": "figure",
             "title": "Feature Attribution"}
    _helper, kwargs = figure_contract._fallback_attribution(
        entry, results, data_report, _round1_registry_labels(), "prediction"
    )
    assert kwargs["n"] == 1000
    assert kwargs["partition_n"] == 3477


def test_round1_dif_fallback_gives_the_helper_the_recorded_dif_block() -> None:
    results, data_report, _spec = _round1_artifacts("psy_hsls")
    dif = results["measurement_results"]["P5_dif"]
    entry = {"id": "psy_fig2_dif", "kind": "figure",
             "title": "DIF Effect Sizes Against Flagging Thresholds"}
    _helper, kwargs = figure_contract._fallback_dif(
        entry, results, data_report, {}, "psychometrics"
    )
    # The helper derives the per-facet n from the recorded analyses, so it
    # must receive the recorded block itself, not a caller-computed n.
    assert kwargs["dif_record"] is dif
    derived = sorted({
        figure_contract._dif_analysed_n(block) for block in dif.values()
        if isinstance(block, dict) and figure_contract._dif_analysed_n(block) is not None
    })
    # X1SEX analyses 18,472; X1SESQ5 analyses the two extreme quintiles
    # (5,021 + 2,673 = 7,694), not the block n 18,472 (the nan group is
    # excluded students, not data).
    assert derived == [7694, 18472]


def _call_helper(helper, kwargs: dict, tmp_path: Path) -> dict:
    kwargs = dict(kwargs)
    kwargs["out_dir"] = str(tmp_path)
    return helper(**kwargs)


def test_round1_dif_sidecar_carries_the_recorded_facet_ns(tmp_path: Path) -> None:
    results, data_report, _spec = _round1_artifacts("psy_hsls")
    entry = {"id": "psy_fig2_dif", "kind": "figure",
             "title": "DIF Effect Sizes Against Flagging Thresholds"}
    helper, kwargs = figure_contract._fallback_dif(
        entry, results, data_report, {}, "psychometrics"
    )
    sidecar = _call_helper(helper, kwargs, tmp_path)
    encodings_v2 = sidecar.get("encodings_v2") or {}
    facet_ns = encodings_v2.get("facet_ns") or sidecar.get("facet_ns") or {}
    values = sorted(int(value) for value in facet_ns.values())
    # The recorded analyses: X1SEX 18,472; X1SESQ5 7,694 (the two extreme
    # quintiles 5,021 + 2,673; the nan group is excluded students).
    assert values == [7694, 18472], facet_ns
    assert int(sidecar["n"]) in (7694, 18472)
    note = str(sidecar.get("caption_plain") or sidecar.get("caption") or "")
    assert "18,472" in note and "7,694" in note, note


def test_round1_attribution_sidecar_and_note_disclose_sample_and_partition(
    tmp_path: Path,) -> None:
    results, data_report, _spec = _round1_artifacts("ho_pred")
    entry = {"id": "pred_fig3_attribution", "kind": "figure",
             "title": "Feature Attribution"}
    helper, kwargs = figure_contract._fallback_attribution(
        entry, results, data_report, _round1_registry_labels(), "prediction"
    )
    sidecar = _call_helper(helper, kwargs, tmp_path)
    encodings = sidecar.get("encodings") or {}
    assert int(encodings.get("shap_sample_n")) == 1000
    assert int(encodings.get("partition_n")) == 3500
    note = str(sidecar.get("caption_plain") or sidecar.get("caption") or "")
    assert "1,000" in note and "3,500" in note, note


def test_round1_paired_attribution_discloses_the_3477_partition(tmp_path: Path) -> None:
    results, data_report, _spec = _round1_artifacts("paired")
    results = json.loads(json.dumps(results))
    results["shap_sample_n"] = 1000  # the recorded SHAP sample n
    entry = {"id": "pred_fig3_attribution", "kind": "figure",
             "title": "Feature Attribution"}
    helper, kwargs = figure_contract._fallback_attribution(
        entry, results, data_report, _round1_registry_labels(), "prediction"
    )
    assert kwargs["n"] == 1000
    assert kwargs["partition_n"] == 3477
    sidecar = _call_helper(helper, kwargs, tmp_path)
    encodings = sidecar.get("encodings") or {}
    assert int(encodings.get("partition_n")) == 3477
    note = str(sidecar.get("caption_plain") or sidecar.get("caption") or "")
    assert "1,000" in note and "3,477" in note, note
