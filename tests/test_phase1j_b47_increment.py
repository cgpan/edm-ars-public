"""Batch 47.7: the increment table reads the run's key names.

Dev round 110's prediction analysis recorded incremental_validity with
auc_baseline and auc_full; _build_increment read only auc_baseline_only /
baseline_auc and auc_baseline_plus_added / full_auc, so both AUC columns were
dropped as empty in every row. Fails before the batch, passes after.
"""
from __future__ import annotations


def test_the_increment_table_reads_auc_baseline_and_auc_full() -> None:
    from src import tables

    record = tables._build_increment(
        {
            "incremental_validity": {
                "delta_auc": 0.0019,
                "delta_auc_ci_lower": -0.0009,
                "delta_auc_ci_upper": 0.0048,
                "auc_baseline": 0.7860,
                "auc_full": 0.7880,
                "n_test": 3398,
            }
        },
        {},
        {},
        "prediction",
    )
    assert record["rows"][0][1:3] == [".786", ".788"]
