---
name: latex-figure-discipline
layer: writing
description: Every generated figure gets a full figure environment with \Description{} and a label that matches every \ref to it; captions come from the figure metadata record, never from the Writer's guess.
trigger_keywords:
  - latex
  - figure
  - includegraphics
  - description
  - acmart
  - caption
  - figure metadata record
  - calibration
  - confusion matrix
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - Writer
  - Analyst
priority: 1
references_skills: []
resources: []
version: "1.3"
rule_severity: mandatory
---

# LaTeX Figure Discipline

Every figure listed in results.json.figures_generated MUST be embedded as a
full figure environment in the paper body. Phase 1d adds a second half:
every figure has a metadata record (fig_<name>.json) recording what it plots, and the
caption is generated from that metadata record. The released p1j paper called two
different models "the best model" one page apart (F10) and described a
calibration plot's largest gap as being in the low-probability bins when the
plot's largest gap was the top bin (F11); both were possible because nothing
connected the image, the caption and the model.

## Basic figure form

    \begin{figure}[h]
    \centering
    \includegraphics[width=\columnwidth]{filename.png}
    \caption{The REQUIRED caption from the Figure contract, copied verbatim.}
    \Description{A text description of the figure for accessibility.}
    \label{fig:label}
    \end{figure}

## Rules (CRITICAL)

1. **Embed every listed figure.** For each filename in figures_generated,
   write a complete figure environment at the first relevant location in the
   text. Never write "Figure \ref{fig:xxx} (not shown)" -- this produces ??
   in the PDF because there is no matching label.
2. **Label must match \ref.** Use the label given in the Figure contract.
3. **\Description{} is required** for every figure environment (acmart
   accessibility requirement). Omitting it causes a compilation warning and a
   real accessibility regression.
4. **Caption comes from the figure metadata, verbatim.** The Figure contract prints a
   REQUIRED caption generated from fig_<name>.json. Copy it into \caption{}
   exactly; do not add a model, a binning scheme or a value that the metadata record
   does not record. If the Analyst recorded no metadata, use the generic
   caption and make no model-specific claim.
5. **Name the model explicitly.** A figure is described by its recorded metadata's
   model, never results.best_model. "The best model" never appears without
   the model name: write "the StackingEnsemble (best model)". A caption or
   sentence that says "the best model" without naming it is a deterministic
   contract violation.
6. **No title inside the image.** APA puts the figure title in the caption.
   The Analyst's generated code must not call set_title / plt.title /
   suptitle on an analysis figure; the Writer must not edit the PNG.
7. **Class labels on a confusion matrix.** The axes carry the class labels
   (for example "0" and "1"), never continuous numeric ticks such as
   -0.5 ... 1.50. The metadata record records class_labels.
8. **Legend numbers are formatted by type.** A bounded statistic has two or
   three decimals and no leading zero (".792", never "0.792"); a count is an
   integer with thousands separators.
9. **Binning is recorded and never guessed.** Equal-width bins are not deciles.
   The metadata record holds the actual scheme and n_bins; the caption must state
   the recorded scheme, and prose must not contradict it.
10. **No value-specific claims without values.** A sentence like "the
    departure is largest in the low-probability bins" may only be written
    when the metadata record holds per-bin values and they show it. Otherwise the
    claim is a caption/text mismatch.

## Analyst contract: results.json figures_metadata

At the ANALYZING stage the figures are produced, so the Analyst records the
metadata the Writer cannot infer. Every figure named in results.figures_generated
MUST have one record in results.figures_metadata, written by the generated code:

    "figures_metadata": [
      {
        "file": "calibration_curve.png",
        "model": "RandomForest",
        "estimand": "calibration_curve",
        "binning": {"scheme": "equal_width", "n_bins": 10},
        "values": [
          {"bin": 1, "predicted": 0.04, "observed": 0.01, "n": 358}
        ],
        "n": 3576,
        "threshold": null,
        "class_labels": null,
        "x_label": "Mean Predicted Probability",
        "y_label": "Fraction of Positives"
      }
    ]

Field rules:

- file: exact filename of the saved figure.
- model: the exact key from results.all_models; null for a multi-model figure
  (ROC / precision-recall curves across the planned models). Never guess.
- estimand: calibration_curve, confusion_matrix, roc_curves,
  precision_recall_curve, feature_importance, partial_dependence,
  residual_plot, other.
- binning: the ACTUAL scheme and n_bins. Equal-width bins are not deciles;
  record equal_width or equal_frequency (or custom/none).
- values: the plotted values. Calibration: one row per bin with predicted
  (mean predicted probability), observed (observed positive rate) and n.
  Confusion matrix: {"tn": .., "fp": .., "fn": .., "tp": .., "labels": ["0", "1"]}.
- n: observations the figure is computed on.
- threshold: the decision threshold for a confusion matrix, else null.
- class_labels: the two class labels exactly as they must appear on the axes.

Generated-code figure rules:

- No title inside the image (set_title, plt.title, suptitle). The APA title is
  the caption generated from this metadata.
- A confusion matrix gets categorical class labels on both axes, never
  continuous numeric ticks such as -0.5 ... 1.5.
- Legend numbers are formatted by type: bounded statistics with two or three
  decimals and no leading zero (.792); counts as integers with separators.

Model and reporting keys required in results.json:

- best_model: the best model overall (highest primary metric).
- best_single_model: the best model whose class is not an ensemble (the best
  of RandomForest / XGBoost / ElasticNet / LogisticRegression when a
  StackingEnsemble wins overall). They are different quantities.
- calibration.model: the model the Brier/ECE/slope/intercept were computed
  for, exactly as it appears in all_models.
- decision_threshold: the threshold used for the confusion matrix and the
  thresholded metrics.
- Per-model metrics so Table 1 can carry them: AUC and its bootstrap CI,
  PR-AUC, balanced accuracy, positive-class recall and precision, Brier score,
  and the Brier skill score when the analysis function computes it. A classification
  paper's subgroup table carries no RMSE/MAE.
- Subgroup entries record n and n_positive; subgroups that could not be scored are
  recorded with their label and n, never represented by another subgroup's count.

## Suggested figure placement

| Figure | Section |
|---|---|
| shap_summary.png, shap_importance.png | Results / Feature Importance subsection |
| pdp_*.png | Results / Feature Importance subsection (after SHAP plots) |
| roc_curves.png | Results / Model Comparison subsection |
| calibration_curve.png, confusion_matrix.png | Results / Model Comparison subsection |
| residual_plot.png (regression only) | Results / Model Comparison subsection |

## Source provenance

Canonical sources: agent_prompts/writer.yaml "Model, Figure and Table
Contract"; src/figure_contract.py (metadata schema, caption generation,
check_figure_contract); src/writer_contract.py (Figure contract block). The
Analyst records figures_metadata per agent_prompts/analyst.yaml.

Merged content from: latex-figure-discipline v1.1 (Phase 1d adds the
metadata/caption contract; no prior content removed).
