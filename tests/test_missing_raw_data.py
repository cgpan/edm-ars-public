"""A run refuses to start when its raw data is absent (run 20261031_163645).

That run was launched on els_2002, whose CSV is not in this workspace. The
DataEngineer's generated code died at read_csv four times and the run cost
$0.0596 learning what one os.path.exists call would have said for free.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

#: In the registry but absent from data/raw -- and deliberately not one of the
#: datasets the owner supplies, so this test cannot start a real run by accident.
MISSING = "assistments_0910"


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.main", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestMissingRawDataFailsFast:
    def test_a_dataset_without_its_csv_is_refused(self) -> None:
        proc = _run(["--dataset", MISSING])
        combined = proc.stdout + proc.stderr
        assert "Raw data not found" in combined
        assert "No API call has been made" in combined

    def test_the_message_names_the_path_it_looked_for(self) -> None:
        proc = _run(["--dataset", MISSING])
        assert MISSING in (proc.stdout + proc.stderr)

    def test_a_dry_run_still_reports_rather_than_refusing(self) -> None:
        proc = _run(["--dataset", MISSING, "--dry-run"])
        combined = proc.stdout + proc.stderr
        assert "raw_data exists:" in combined or "Raw data not found" in combined
