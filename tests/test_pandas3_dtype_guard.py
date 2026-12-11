"""pandas >= 3 must not silently disable the D1 label-passthrough guard.

The guard in src/causal_data_contract.py tested "train_X[c].dtype == object".
Under pandas >= 3 pd.read_csv returns the new "str" dtype, for which that
comparison is False, so a raw label column passed the contract that exists
to stop it -- and requirements.txt permitted pandas 3 (no upper bound).

These tests go through a real CSV round-trip, which is the only way to reach
the failure: an in-memory astype(object) column still compares True and
would hide the defect. They pass on pandas 2 and pandas 3 alike.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.causal_data_contract import (
    CausalDataContractError,
    _is_string_like,
    assert_causal_soo_matrix_contract,
)

PANDAS_3 = pd.__version__.split(".")[0] >= "3"


def _write_run_dir(tmp_path: Path, locale_dtype_col: bool = True) -> Path:
    """A train_X.csv with a binary treatment and, optionally, a raw label column."""
    data = {
        "X1MTHEFF_binary": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
        "X1TXMTSC": [55.1, 60.2, 49.3, 51.0, 58.8, 47.5, 62.1, 44.2, 57.3, 50.9],
    }
    if locale_dtype_col:
        data["X1LOCALE"] = ["City", "Suburb", "Rural", "City", "Suburb",
                            "Rural", "City", "Suburb", "Rural", "City"]
    pd.DataFrame(data).to_csv(tmp_path / "train_X.csv", index=False)
    return tmp_path


SPEC = {
    "task_type": "causal_soo",
    "treatment": {"variable": "X1MTHEFF", "operationalization": "median_split_binary"},
}


class TestStringLikePredicate:
    def test_object_dtype_is_caught(self) -> None:
        assert _is_string_like(pd.Series(["a", "b"], dtype=object)) is True

    def test_csv_round_trip_is_caught(self, tmp_path: Path) -> None:
        # This is the column shape that defeated the old comparison.
        df = pd.DataFrame({"x": ["City", "Suburb"]})
        df.to_csv(tmp_path / "x.csv", index=False)
        back = pd.read_csv(tmp_path / "x.csv")["x"]
        assert _is_string_like(back) is True

    def test_numeric_is_not_caught(self) -> None:
        assert _is_string_like(pd.Series([1.0, 2.0])) is False

    def test_bool_is_not_caught(self) -> None:
        assert _is_string_like(pd.Series([True, False])) is False

    def test_category_is_caught(self) -> None:
        assert _is_string_like(pd.Series(["a"], dtype="category")) is True


class TestContractCatchesPassthrough:
    def test_label_column_raises_a_contract_error(self, tmp_path: Path) -> None:
        _write_run_dir(tmp_path)
        with pytest.raises(CausalDataContractError, match="string/object-dtype"):
            assert_causal_soo_matrix_contract(tmp_path, SPEC)

    def test_the_old_predicate_would_have_missed_it(self, tmp_path: Path) -> None:
        """Guard against the test passing for the wrong reason.

        On pandas >= 3 the pre-fix condition is False for this column, so the
        test above can only pass because the predicate changed.
        """
        _write_run_dir(tmp_path)
        back = pd.read_csv(tmp_path / "train_X.csv")
        old_predicate = bool(back["X1LOCALE"].dtype == object)
        if PANDAS_3:
            assert old_predicate is False, (
                "expected pandas >= 3 to give this column a non-object dtype; "
                f"got {back['X1LOCALE'].dtype}"
            )
        assert _is_string_like(back["X1LOCALE"]) is True

    def test_clean_matrix_still_passes(self, tmp_path: Path) -> None:
        _write_run_dir(tmp_path, locale_dtype_col=False)
        assert_causal_soo_matrix_contract(tmp_path, SPEC)  # no raise

    def test_non_causal_task_type_is_a_noop(self, tmp_path: Path) -> None:
        _write_run_dir(tmp_path)
        assert_causal_soo_matrix_contract(tmp_path, {"task_type": "prediction"})


class TestHelperCategoricalDispatch:
    def test_string_column_takes_the_categorical_branch(self) -> None:
        from src.analysis_helpers import is_categorical_column

        df = pd.DataFrame({"c": ["a", "b"]})
        assert is_categorical_column(df["c"]) is True

    def test_numeric_column_does_not(self) -> None:
        from src.analysis_helpers import is_categorical_column

        assert is_categorical_column(pd.Series([1.0, 2.0])) is False

    def test_category_dtype_does(self) -> None:
        from src.analysis_helpers import is_categorical_column

        assert is_categorical_column(pd.Series(["a", "b"], dtype="category")) is True
