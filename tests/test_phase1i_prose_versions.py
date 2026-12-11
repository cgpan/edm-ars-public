"""Phase 1i I12 / K10: the Writer's version block carries the run's R runtime.

Production path: the block is built by src.versions.environment_versions ->
versions_block, the same functions src/agents/writer.py calls before the Writer
prompt is assembled. The fixtures are the recorded round-2 cells whose papers
said "R 4.4" while run_environment.json recorded 4.2.2.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.versions import environment_versions, versions_block, write_versions

REPO = Path(__file__).resolve().parents[1]
CELL = REPO / "output" / "p1h_smoke_r2_psy_els_mathse_calibration_r1"
CELL_EFFICACY = REPO / "output" / "p1h_smoke_r2_ho_psy_efficacy_calibration_r1"
CELL_INTEREST = REPO / "output" / "p1h_smoke_r2_ho_psy_interest_identity_invariance_r1"


def _require(cell: Path) -> None:
    assert (cell / "run_environment.json").is_file(), "recorded fixture missing: " + str(cell)


class TestRVersionFromRunEnvironment:
    def test_psy_els_block_carries_the_recorded_r_runtime(self) -> None:
        _require(CELL)
        versions = environment_versions(str(CELL))
        assert versions["r_runtime"] == {"version": "4.2.2", "image": "edm-ars-sandbox:r4"}
        block = versions_block(versions)
        assert "- R 4.2.2" in block
        # The instruction must stop the model from respelling or inventing.
        assert "never respell" in block
        assert "never write 1.x" in block

    def test_every_recorded_round_2_cell_gets_its_own_r_runtime(self) -> None:
        for cell in (CELL, CELL_EFFICACY, CELL_INTEREST):
            _require(cell)
            versions = environment_versions(str(cell))
            assert versions["r_runtime"]["version"] == "4.2.2", str(cell)
            assert "- R 4.2.2" in versions_block(versions), str(cell)

    def test_write_versions_records_the_r_runtime(self, tmp_path: Path) -> None:
        _require(CELL)
        versions = environment_versions(str(CELL))
        path = write_versions(str(tmp_path), versions)
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        assert payload["r_runtime"]["version"] == "4.2.2"
        # The Writer prompt block and the recorded manifest are one source.
        assert "- R 4.2.2" in versions_block(payload)

    def test_a_cell_without_the_start_record_gets_no_invented_r_version(self, tmp_path: Path) -> None:
        versions = environment_versions(str(tmp_path))
        assert "r_runtime" not in versions
        block = versions_block(versions)
        import re

        assert not re.search(r"(?m)^- R \d", block)  # no runtime line
        assert "never respell" in block

    def test_the_writer_stage_passes_the_run_record(self) -> None:
        source = (REPO / "src" / "agents" / "writer.py").read_text(encoding="utf-8")
        assert "environment_versions(self.ctx.output_dir)" in source
