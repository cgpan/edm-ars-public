"""Batch 61 live Rscript integration tests for r_helpers/dif_ordinal.R + psy_dif + decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers, decisions, tables
from src.r_bridge import RBridgeError


def test_psy_dif_matrix_sampled_zero_complete_rows_flags_planted_dif() -> None:
    rng = np.random.default_rng(2026112601)
    n_rows = 420
    theta = rng.normal(0.0, 1.0, size=n_rows)
    grp = ["Female" if i < 210 else "Male" for i in range(n_rows)]
    cols = ["ITEM_AA", "ITEM_BB", "ITEM_CC", "ITEM_DD", "ITEM_EE", "ITEM_FF"]
    data: dict[str, list[float]] = {c: [] for c in cols}
    for i in range(n_rows):
        missing_slot = i % 6  # 5-of-6 matrix sampling: EVERY row has 1 item missing -> n_complete == 0
        for j, col in enumerate(cols):
            if j == missing_slot:
                data[col].append(np.nan)
                continue
            shift = 1.35 if (j == 0 and grp[i] == "Male") else 0.0
            latent = theta[i] + rng.normal(0.0, 0.55) + shift
            cat = int(np.digitize(latent, bins=[-0.9, 0.0, 0.9]) + 1)
            data[col].append(float(cat))
    # Append 5 rows with missing/"nan" group strings to test missing-group normalization (S2.3)
    for col in cols:
        data[col].extend([1.0, 2.0, 3.0, 4.0, 2.0])
    grp_extended = grp + ["nan", "", "None", "NA", "<NA>"]
    df = pd.DataFrame(data)

    res = analysis_helpers.psy_dif(df, group=grp_extended)
    assert res["method"] == "available_rest_mean"
    assert res["n_complete"] == 0
    assert res["n"] == 420
    assert res["groups"] == {"Female": 210, "Male": 210}
    assert len(res["items"]) == 6
    by_item = {row["item"]: row for row in res["items"]}
    assert by_item["ITEM_AA"]["flagged"] is True
    assert by_item["ITEM_AA"]["n_used"] > 300

    results = {"measurement_results": {"P5_dif": {"GRP_SEX": res}}}
    updated_res = analysis_helpers.ensure_dif_n_consistent(results)
    assert updated_res.get("dif_n_corrections", []) == []
    assert updated_res["measurement_results"]["P5_dif"]["GRP_SEX"]["n"] == 420
    dif_tbl = tables._build_dif(
        results,
        {},
        {c: f"Label {c[-2:]}" for c in cols} | {"GRP_SEX": "Student sex"},
        "psychometric",
    )
    assert dif_tbl is not None
    assert len(dif_tbl["rows"]) == 6


def test_psy_dif_hybrid_bridge_rows_uses_available_rest_mean() -> None:
    rng = np.random.default_rng(2026112602)
    n_rows = 400
    theta = rng.normal(0.0, 1.0, size=n_rows)
    grp = ["G_LOW" if i % 2 == 0 else "G_HIGH" for i in range(n_rows)]
    cols = ["ITEM_AA", "ITEM_BB", "ITEM_CC", "ITEM_DD", "ITEM_EE", "ITEM_FF"]
    mat = np.zeros((n_rows, 6), dtype=float)
    for i in range(n_rows):
        for j in range(6):
            val = theta[i] + rng.normal(0.0, 0.6)
            mat[i, j] = float(int(np.digitize(val, bins=[-0.8, 0.0, 0.8]) + 1))
        # First 35 rows are complete bridge rows; remaining 365 rows have 1 missing item (35 < 0.5 * 400)
        if i >= 35:
            mat[i, i % 6] = np.nan
    df = pd.DataFrame(mat, columns=cols)
    res = analysis_helpers.psy_dif(df, group=grp, levels=["G_LOW", "G_HIGH"])
    assert res["method"] == "available_rest_mean"
    assert res["n_complete"] == 35
    assert res["n"] == 400


def test_psy_dif_binary_two_category_items_work_in_both_branches() -> None:
    rng = np.random.default_rng(2026112603)
    n_rows = 240
    theta = rng.normal(0.0, 1.0, size=n_rows)
    grp = ["Ref" if i < 120 else "Focal" for i in range(n_rows)]
    cols = ["BIN_AA", "BIN_BB", "BIN_CC", "BIN_DD", "BIN_EE"]
    mat = np.zeros((n_rows, 5), dtype=float)
    for i in range(n_rows):
        for j in range(5):
            shift = 1.6 if (j == 0 and grp[i] == "Focal") else 0.0
            prob = 1.0 / (1.0 + np.exp(-(theta[i] + shift)))
            mat[i, j] = float(rng.binomial(1, prob))
    df_complete = pd.DataFrame(mat, columns=cols)
    res_complete = analysis_helpers.psy_dif(df_complete, group=grp, levels=["Ref", "Focal"])
    assert res_complete["n"] == 240
    assert {r["item"] for r in res_complete["items"]} == set(cols)
    assert next(r for r in res_complete["items"] if r["item"] == "BIN_AA")["flagged"] is True

    # Also check sparse binary items (Branch B)
    mat_sparse = mat.copy()
    for i in range(n_rows):
        mat_sparse[i, i % 5] = np.nan
    df_sparse = pd.DataFrame(mat_sparse, columns=cols)
    res_sparse = analysis_helpers.psy_dif(df_sparse, group=grp, levels=["Ref", "Focal"])
    assert res_sparse["method"] == "available_rest_mean"
    assert res_sparse["n"] == 240
    assert next(r for r in res_sparse["items"] if r["item"] == "BIN_AA")["flagged"] is True


def test_psy_dif_unestimable_all_missing_fails_closed() -> None:
    df_tiny = pd.DataFrame(
        {
            "ITEM_AA": [1.0, np.nan, 2.0, np.nan],
            "ITEM_BB": [np.nan, 2.0, np.nan, 1.0],
            "ITEM_CC": [1.0, 2.0, np.nan, np.nan],
        }
    )
    with pytest.raises(RBridgeError):
        analysis_helpers.psy_dif(df_tiny, group=["A", "B", "A", "B"], levels=["A", "B"])

    results = {
        "measurement_results": {
            "P5_dif": {"GRP_SEX": {"error": "RBridgeError: dif_ordinal.R failed"}}
        }
    }
    updated, _ = decisions.apply_decisions(results)
    assert updated["dif_flagged_items"] == []
    assert "dif_flagged_items" not in decisions.decision_sentences(
        decisions.compute_decisions(updated),
        dif_evaluated=decisions._dif_items_evaluated(updated),
    )
