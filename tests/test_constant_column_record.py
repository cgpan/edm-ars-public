"""The Q19 drop is written into the artifact, not only the log.

run_20261031_203534 dropped two constant columns (the mechanism working as the
owner approved) and then wrote a data_report.json with no record of it: the
DataEngineer had already written that file, so mutating ctx.data_report was
invisible to anything reading the run.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from src.orchestrator import Orchestrator


def _orch(tmp_path) -> Orchestrator:
    orch = Orchestrator.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(output_dir=str(tmp_path), data_report={})
    orch._log = lambda *a, **k: None  # type: ignore[method-assign]
    return orch


DROPPED = {"columns": ["X1SEX_2.0", "X1RACE_8.0"], "n_before": 16, "n_after": 14, "n_rows": 3462}


class TestRecord:
    def test_the_drop_is_written_into_the_data_report_file(self, tmp_path) -> None:
        (tmp_path / "data_report.json").write_text(
            json.dumps({"analytic_n": 21678, "validation_passed": True}), encoding="utf-8"
        )
        orch = _orch(tmp_path)
        orch._record_constant_column_drop(DROPPED)
        payload = json.loads((tmp_path / "data_report.json").read_text(encoding="utf-8"))
        assert payload["constant_columns_dropped"] == ["X1SEX_2.0", "X1RACE_8.0"]
        assert payload["constant_columns_dropped_detail"]["n_before"] == 16
        # The agent's own fields must survive the rewrite.
        assert payload["analytic_n"] == 21678

    def test_the_in_memory_report_is_updated_too(self, tmp_path) -> None:
        (tmp_path / "data_report.json").write_text(json.dumps({}), encoding="utf-8")
        orch = _orch(tmp_path)
        orch._record_constant_column_drop(DROPPED)
        assert orch.ctx.data_report["constant_columns_dropped"] == DROPPED["columns"]

    def test_a_missing_file_is_not_an_error(self, tmp_path) -> None:
        orch = _orch(tmp_path)
        orch._record_constant_column_drop(DROPPED)
        assert orch.ctx.data_report["constant_columns_dropped"] == DROPPED["columns"]

    def test_a_corrupt_file_is_not_an_error(self, tmp_path) -> None:
        (tmp_path / "data_report.json").write_text("{not json", encoding="utf-8")
        orch = _orch(tmp_path)
        orch._record_constant_column_drop(DROPPED)
        assert orch.ctx.data_report["constant_columns_dropped"] == DROPPED["columns"]
