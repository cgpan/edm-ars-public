"""A failed DataEngineer attempt leaves its script behind.

run_20261031_191325 aborted with "0 rows after outcome drop". The registry
definition of the outcome and the CSV's actual labels were checked by hand and
both were correct, so the defect was in the generated code -- which had already
been deleted. Four consecutive DE failures produced no readable evidence.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.orchestrator import Orchestrator, preserve_failed_script


def _orch(tmp_path) -> Orchestrator:
    orch = Orchestrator.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(output_dir=str(tmp_path), errors=[])
    orch._log = lambda *a, **k: None  # type: ignore[method-assign]
    return orch


class TestPreservation:
    def test_the_failing_script_is_copied_aside(self, tmp_path) -> None:
        (tmp_path / "_generated_script.py").write_text("print('boom')\n", encoding="utf-8")
        orch = _orch(tmp_path)
        preserve_failed_script(str(tmp_path), "validation")
        copy = tmp_path / "_failed_script_validation.py"
        assert copy.exists()
        assert "boom" in copy.read_text(encoding="utf-8")
        # The original is untouched, so the DE can overwrite it on retry.
        assert (tmp_path / "_generated_script.py").exists()

    def test_a_missing_script_is_not_an_error(self, tmp_path) -> None:
        orch = _orch(tmp_path)
        preserve_failed_script(str(tmp_path), "validation")
        assert not (tmp_path / "_failed_script_validation.py").exists()

    def test_two_failures_keep_two_snapshots(self, tmp_path) -> None:
        (tmp_path / "_generated_script.py").write_text("attempt one\n", encoding="utf-8")
        orch = _orch(tmp_path)
        preserve_failed_script(str(tmp_path), "a")
        (tmp_path / "_generated_script.py").write_text("attempt two\n", encoding="utf-8")
        preserve_failed_script(str(tmp_path), "b")
        assert "one" in (tmp_path / "_failed_script_a.py").read_text(encoding="utf-8")
        assert "two" in (tmp_path / "_failed_script_b.py").read_text(encoding="utf-8")
