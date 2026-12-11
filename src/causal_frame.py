"""The canonical causal analysis frame (Phase 1h round-1 F4).

The causal-mode data contract puts the outcome in train_y.csv/test_y.csv, NOT
in train_X.csv/test_X.csv. The Analyst's generated code must nevertheless
estimate M1/M6/M7 on a frame that carries the treatment, the outcome and the
cluster ids together. In round 1 the ITR cell's generated code concatenated
only train_X + test_X and then indexed df_all[outcome_col]; the outcome column
did not exist and M1/M6/M7 all failed with "['X4EVRATNDCLG'] not in index".

This module builds the joined frame deterministically, host-side, from the
run's own files: row-aligned concatenation of the X matrices, the outcome
column appended from the y files, a split flag, and the school/group ids when
the run wrote them. Every length is asserted, so a misaligned analysis is
impossible: the helper raises rather than writing a frame that does not match.

It is written once per causal run (after ENGINEERING validation) and named in
the Analyst prompt as the frame for estimators that need y and treatment
together. It is NOT a feature matrix: train_X.csv stays the model matrix.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

FRAME_NAME = "analysis_frame.csv"
SPLIT_COLUMN = "split"
GROUP_COLUMN = "_school_id"

#: Task types whose estimators (M1..M7, DoWhy, IPW) need treatment + outcome
#: + covariates in one frame.
CAUSAL_TASK_TYPES: tuple[str, ...] = (
    "causal_soo",
    "causal_itr",
    "causal_did",
    "causal_soe",
)


def _read_csv(path: str):
    import pandas as pd

    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return None


def _treatment_column(spec: Optional[dict], columns) -> Optional[str]:
    """The treatment column present in the X matrices.

    The spec's treatment variable may be pre-binarized by the DataEngineer
    (e.g. X1MTHEFF -> X1MTHEFF_binary) and derived names are used as-is; the
    contract also allows either spelling. This helper never guesses a proxy:
    it returns None when no declared treatment spelling is present.
    """
    variable = ""
    if isinstance(spec, dict):
        variable = str(((spec.get("treatment") or {}) or {}).get("variable") or "")
    candidates = [variable, variable + "_binary", variable + "_derived"]
    names = [str(column) for column in columns]
    lowered = {name.lower(): name for name in names}
    for candidate in candidates:
        if not candidate:
            continue
        if candidate in names:
            return candidate
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _attach_groups(frame, output_dir: str, split: str):
    import pandas as pd

    path = os.path.join(output_dir, split + "_school_ids.csv")
    frame = frame.reset_index(drop=True)
    try:
        groups = pd.read_csv(path)
    except (OSError, ValueError):
        return frame, None
    if len(groups) != len(frame):
        raise ValueError(
            "causal analysis frame: " + split + "_school_ids.csv has "
            + str(len(groups)) + " rows but " + split + "_X.csv has "
            + str(len(frame)) + "; the cluster ids cannot be row-aligned"
        )
    column = str(groups.columns[0])
    frame[GROUP_COLUMN] = groups[column].to_numpy()
    return frame, column


def build_causal_analysis_frame(
    output_dir: str,
    spec: Optional[dict] = None,
    protected_attributes: Optional[list] = None,
) -> dict[str, Any]:
    """Write <output_dir>/analysis_frame.csv and return its record.

    protected_attributes is the dataset's list of protected attributes (the
    dataset adapter's get_protected_attributes). When it is given, the record
    carries it under "protected_attributes": the policy-value helper, which
    runs in the run folder and cannot ask the adapter, reads its group names
    there. The host writes this record after every data-preparation cycle, so
    the names do not depend on a file the generated code writes.

    Raises ValueError when the run's causal files are missing or misaligned:
    a joined frame that silently drops rows would be worse than no frame.
    """
    import pandas as pd

    output_dir = str(output_dir)
    paths = {
        "train_X": os.path.join(output_dir, "train_X.csv"),
        "test_X": os.path.join(output_dir, "test_X.csv"),
        "train_y": os.path.join(output_dir, "train_y.csv"),
        "test_y": os.path.join(output_dir, "test_y.csv"),
    }
    for name, path in paths.items():
        if not os.path.isfile(path):
            raise ValueError("causal analysis frame: " + name + ".csv is missing")
    train_X = _read_csv(paths["train_X"])
    test_X = _read_csv(paths["test_X"])
    train_y = _read_csv(paths["train_y"])
    test_y = _read_csv(paths["test_y"])
    if train_X is None or test_X is None or train_y is None or test_y is None:
        raise ValueError("causal analysis frame: a causal input CSV could not be read")
    outcome_col = str(train_y.columns[0])
    test_outcome = str(test_y.columns[0])
    if test_outcome != outcome_col:
        raise ValueError(
            "causal analysis frame: train_y outcome column is "
            + repr(outcome_col)
            + " but test_y names "
            + repr(test_outcome)
        )
    if len(train_X) != len(train_y):
        raise ValueError(
            "causal analysis frame: train_X has "
            + str(len(train_X))
            + " rows but train_y has "
            + str(len(train_y))
        )
    if len(test_X) != len(test_y):
        raise ValueError(
            "causal analysis frame: test_X has "
            + str(len(test_X))
            + " rows but test_y has "
            + str(len(test_y))
        )
    if outcome_col in train_X.columns:
        raise ValueError(
            "causal analysis frame: the outcome " + repr(outcome_col)
            + " is already a train_X column; train_X must stay a feature matrix"
        )
    train = train_X.copy()
    train[outcome_col] = train_y[outcome_col].to_numpy()
    train["_split"] = "train"
    test = test_X.copy()
    test[outcome_col] = test_y[outcome_col].to_numpy()
    test["_split"] = "test"
    train, group_column = _attach_groups(train, output_dir, "train")
    test, _test_group = _attach_groups(test, output_dir, "test")
    frame = pd.concat([train, test], axis=0, ignore_index=True, sort=False)
    treatment_col = _treatment_column(spec, frame.columns)
    if treatment_col is None:
        raise ValueError(
            "causal analysis frame: the declared treatment column is not in "
            "train_X.csv/test_X.csv (spec treatment: "
            + repr(((spec or {}).get("treatment") or {}).get("variable"))
            + ")"
        )
    path = os.path.join(output_dir, FRAME_NAME)
    frame.to_csv(path, index=False)
    record = {
        "path": path,
        "schema": "phase1h-causal-analysis-frame/1",
        "n": int(len(frame)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "columns": [str(column) for column in frame.columns],
        "outcome_col": outcome_col,
        "treatment_col": treatment_col,
        "group_col": group_column,
        "sha256": _sha256_file(path),
    }
    if isinstance(protected_attributes, (list, tuple)):
        record["protected_attributes"] = [
            str(name).strip()
            for name in protected_attributes
            if isinstance(name, str) and name.strip()
        ]
    try:
        record_path = os.path.join(output_dir, "analysis_frame.json")
        with open(record_path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
    except OSError:
        pass
    return record


def _sha256_file(path: str) -> Optional[str]:
    import hashlib

    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def prompt_lines(output_dir: str) -> list[str]:
    """The Analyst prompt block that names the joined causal frame."""
    return [
        "**CAUSAL TASK FRAME - the outcome is NOT in train_X.csv.**",
        "For M1/M6/M7 (and any estimator that needs the treatment, the outcome and the "
        "school/cluster ids in one frame), read the host-built joined frame:",
        "- analysis_frame (causal tasks only; row-aligned X + outcome + split + school ids): "
        + os.path.join(output_dir, FRAME_NAME),
        "```python",
        "frame = pd.read_csv(analysis_frame_path)",
        "T = frame[treatment_col]       # treatment column is present",
        "Y = frame[outcome_col]         # outcome column is present HERE, not in train_X",
        "groups = frame['_school_id'] if '_school_id' in frame.columns else None",
        "```",
        "Never do df = pd.concat([train_X, test_X]) and then df[outcome_col]: that KeyError "
        "is what killed the round-1 ITR cell. The frame's split column is '_split' "
        "(train/test); train_X.csv remains the model matrix for prediction code.",
        "",
    ]
