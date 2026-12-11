"""Generated tables (audit issue 2, second half).

A prose numeral now comes from a macro; a table CELL used to be typed like
everything else. These tests pin the generated tables and, as importantly, the
cases where the honest answer is "there is no table".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.tables import (
    model_comparison,
    subgroup_table,
    tables_block,
    write_tables,
)

RESULTS = {
    "best_model": "XGBoost",
    "all_models": {
        "XGBoost": {"auc": 0.8123, "auc_ci_lower": 0.79, "auc_ci_upper": 0.834},
        "RandomForest": {"auc": 0.79},
    },
    "subgroup_performance": {
        "X1SEX": {"Male": {"auc": 0.8, "n": 7800}, "Female": {"auc": 0.82, "n": 7592}}
    },
}


class TestModelComparison:
    def test_the_table_is_a_complete_environment(self) -> None:
        text = model_comparison(RESULTS) or ""
        for fragment in ("\\begin{table}", "\\toprule", "\\midrule",
                         "\\bottomrule", "\\end{tabular}", "\\end{table}"):
            assert fragment in text

    def test_every_model_is_a_row(self) -> None:
        text = model_comparison(RESULTS) or ""
        assert "RandomForest" in text and "XGBoost (best)" in text

    def test_values_are_formatted_not_raw_floats(self) -> None:
        text = model_comparison(RESULTS) or ""
        assert ".812" in text
        assert "0.8123" not in text

    def test_a_missing_metric_is_a_dash_not_a_zero(self) -> None:
        text = model_comparison({"all_models": {"A": {"auc": 0.7}}}) or ""
        assert "RMSE" not in text, "a metric nobody measured must not get a column"

    def test_a_missing_ci_is_dashed(self) -> None:
        text = model_comparison(RESULTS) or ""
        assert "[.790, .834]" in text
        assert "--" in text  # RandomForest has no CI

    def test_no_models_means_no_table(self) -> None:
        assert model_comparison({}) is None
        assert model_comparison({"all_models": {}}) is None

    def test_nan_is_not_printed(self) -> None:
        text = model_comparison({"all_models": {"A": {"auc": float("nan")}}})
        assert text is None


class TestSubgroupTable:
    def test_levels_become_rows(self) -> None:
        text = subgroup_table(RESULTS) or ""
        assert "X1SEX" in text and "Female" in text
        # F18 (Phase 1d): counts carry thousands separators now (7,592).
        assert "7{,}592" in text

    def test_no_subgroups_means_no_table(self) -> None:
        assert subgroup_table({}) is None
        assert subgroup_table({"subgroup_performance": {}}) is None


class TestWriteTables:
    def test_files_land_under_tables(self, tmp_path: Path) -> None:
        written = write_tables(RESULTS, str(tmp_path))
        assert {t.name for t in written} == {"model_comparison", "subgroup_performance"}
        for table in written:
            assert (tmp_path / "tables" / f"{table.name}.tex").exists()

    def test_counts_describe_the_table(self, tmp_path: Path) -> None:
        written = {t.name: t for t in write_tables(RESULTS, str(tmp_path))}
        assert written["model_comparison"].n_rows == 2
        assert written["subgroup_performance"].n_rows == 2

    def test_no_results_writes_nothing(self, tmp_path: Path) -> None:
        assert write_tables(None, str(tmp_path)) == []
        assert not (tmp_path / "tables").exists()

    def test_a_second_call_is_idempotent(self, tmp_path: Path) -> None:
        first = write_tables(RESULTS, str(tmp_path))
        second = write_tables(RESULTS, str(tmp_path))
        assert [t.name for t in first] == [t.name for t in second]


class TestPromptBlock:
    def test_the_block_names_the_inputs(self, tmp_path: Path) -> None:
        block = tables_block(write_tables(RESULTS, str(tmp_path)))
        assert "\\input{tables/model_comparison}" in block
        assert "do NOT retype a cell" in block

    def test_no_tables_means_no_results_table(self) -> None:
        assert "Do not present a results table" in tables_block([])


class TestWriterWiring:
    def _writer(self, tmp_path: Path) -> Any:
        from src.agents.writer import Writer
        from src.context import PipelineContext

        ctx = PipelineContext(
            dataset_name="hsls09_public", raw_data_path="x.csv",
            output_dir=str(tmp_path),
        )
        writer = Writer.__new__(Writer)
        writer.ctx = ctx
        writer.agent_name = "Writer"
        return writer

    def test_the_writer_writes_the_tables(self, tmp_path: Path) -> None:
        from src.agents.writer import Writer

        writer = self._writer(tmp_path)
        block = Writer._write_generated_tables(writer, RESULTS)  # type: ignore[attr-defined]
        assert "model_comparison" in block
        assert (tmp_path / "tables" / "model_comparison.tex").exists()

    def test_a_failure_is_recorded(self, tmp_path: Path, monkeypatch: object) -> None:
        import src.tables as tables_mod
        from src.agents.writer import Writer

        def boom(*args: object, **kwargs: object) -> object:
            raise RuntimeError("boom")

        monkeypatch.setattr(tables_mod, "write_tables", boom)  # type: ignore[attr-defined]
        writer = self._writer(tmp_path)
        assert Writer._write_generated_tables(writer, RESULTS) == ""  # type: ignore[attr-defined]
        assert any("tables" in e for e in writer.ctx.errors)
