"""Q19: constant test columns are dropped and recorded, not refused.

Owner decision, 2026-10-31. run_20261031_162507 aborted in ENGINEERING because
four of 43 test columns were constant across 3,462 rows -- ordinary for one-hot
dummies of rare categories in a 20% test split. The columns cannot move a test
prediction, so they are dropped from both splits and the drop is recorded.
"""
from __future__ import annotations

import csv
from pathlib import Path

from src.orchestrator import check_constant_test_columns, drop_constant_test_columns


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _read(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


class TestDrop:
    def test_a_constant_column_is_dropped_from_both_splits(self, tmp_path: Path) -> None:
        header = ["a", "rare", "b"]
        _write(tmp_path / "test_X.csv", header, [["1", "0", "2"], ["3", "0", "4"]])
        _write(tmp_path / "train_X.csv", header, [["1", "0", "2"], ["3", "1", "4"]])
        record = drop_constant_test_columns(str(tmp_path))
        assert record is not None
        assert record["columns"] == ["rare"]
        assert record["n_before"] == 3 and record["n_after"] == 2
        test_header, test_rows = _read(tmp_path / "test_X.csv")
        train_header, _ = _read(tmp_path / "train_X.csv")
        assert test_header == ["a", "b"]
        assert train_header == ["a", "b"]
        assert test_rows[0] == ["1", "2"]

    def test_a_varying_matrix_is_left_alone(self, tmp_path: Path) -> None:
        _write(tmp_path / "test_X.csv", ["a"], [["1"], ["2"]])
        assert drop_constant_test_columns(str(tmp_path)) is None

    def test_no_test_file_is_a_no_op(self, tmp_path: Path) -> None:
        assert drop_constant_test_columns(str(tmp_path)) is None

    def test_a_single_row_test_split_is_a_no_op(self, tmp_path: Path) -> None:
        _write(tmp_path / "test_X.csv", ["a"], [["1"]])
        assert drop_constant_test_columns(str(tmp_path)) is None

    def test_the_check_then_passes(self, tmp_path: Path) -> None:
        header = [f"c{i}" for i in range(6)]
        rows = [[str(i)] + ["0"] * 5 for i in range(4)]
        _write(tmp_path / "test_X.csv", header, rows)
        assert check_constant_test_columns(str(tmp_path)) is not None
        drop_constant_test_columns(str(tmp_path))
        assert check_constant_test_columns(str(tmp_path)) is None
