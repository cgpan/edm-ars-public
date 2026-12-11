"""Batch 27: a run reads the data of its locked spec's dataset.

A locked spec names its dataset. The run itself read ``--dataset``, whose
default was hsls09_public: a spec for ELS:2002 started without the flag built
its adapter, its raw-data path and its context for HSLS:09. Every script in the
repository passes the flag together with the spec and the two agree, so no
scripted run was affected; a start by hand without the flag was.

Two barriers keep these tests from starting a run. Every subprocess call
carries --dry-run, which returns before the pipeline is started. And every call
is given a temporary config whose raw-data folder is empty, so that if the
dry-run branch ever fell through (it did once, in Phase 1f) the entry point
would stop at "Raw data not found" before any model call.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.dataset_adapter import create_dataset_adapter
from src.main import _DEFAULT_DATASET, check_resume_dataset, resolve_run_dataset

ROOT = Path(__file__).parent.parent
ELS_SPEC = ROOT / "runs" / "fixtures" / "spec_psy_els_mathse_calibration.json"
HSLS_SPEC = ROOT / "runs" / "fixtures" / "spec_x1mtheff_x4college.json"


class TestResolveRunDataset:
    def test_the_default_when_nothing_names_a_dataset(self) -> None:
        assert resolve_run_dataset(None, None) == _DEFAULT_DATASET == "hsls09_public"
        assert resolve_run_dataset(None, {}) == _DEFAULT_DATASET
        assert resolve_run_dataset(None, {"dataset": ""}) == _DEFAULT_DATASET

    def test_the_flag_decides_without_a_spec(self) -> None:
        assert resolve_run_dataset("els_2002", None) == "els_2002"
        assert resolve_run_dataset("els_2002", {"task_type": "prediction"}) == "els_2002"

    def test_the_spec_decides_when_it_names_one(self) -> None:
        assert resolve_run_dataset(None, {"dataset": "els_2002"}) == "els_2002"
        assert resolve_run_dataset("els_2002", {"dataset": "els_2002"}) == "els_2002"
        assert resolve_run_dataset(" els_2002 ", {"dataset": "els_2002"}) == "els_2002"

    def test_a_flag_that_contradicts_the_spec_is_refused(self) -> None:
        with pytest.raises(ValueError) as caught:
            resolve_run_dataset("hsls09_public", {"dataset": "els_2002"})
        message = str(caught.value)
        assert "'els_2002'" in message and "'hsls09_public'" in message
        assert "No API call has been made" in message

    def test_names_are_compared_as_written(self) -> None:
        with pytest.raises(ValueError):
            resolve_run_dataset("ELS_2002", {"dataset": "els_2002"})

    @pytest.mark.parametrize("empty", ["", "   "])
    def test_a_flag_given_with_no_name_is_refused_not_defaulted(self, empty: str) -> None:
        for spec in (None, {}, {"dataset": "els_2002"}):
            with pytest.raises(ValueError) as caught:
                resolve_run_dataset(empty, spec)
            assert "given with no name" in str(caught.value)


class TestResumeStaysOnItsDataset:
    def _checkpoint(self, folder: Path, payload: object) -> None:
        (folder / "checkpoint.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_the_same_dataset_resumes(self, tmp_path: Path) -> None:
        self._checkpoint(tmp_path, {"dataset_name": "els_2002"})
        check_resume_dataset(str(tmp_path), "els_2002")

    def test_another_dataset_is_refused_with_both_names(self, tmp_path: Path) -> None:
        self._checkpoint(tmp_path, {"dataset_name": "els_2002"})
        with pytest.raises(ValueError) as caught:
            check_resume_dataset(str(tmp_path), "hsls09_public")
        message = str(caught.value)
        assert "'els_2002'" in message and "'hsls09_public'" in message
        assert "No API call has been made" in message

    def test_nothing_to_compare_is_not_a_refusal(self, tmp_path: Path) -> None:
        check_resume_dataset(str(tmp_path), "hsls09_public")  # no checkpoint
        self._checkpoint(tmp_path, {"current_state": "ANALYZING"})  # names no dataset
        check_resume_dataset(str(tmp_path), "hsls09_public")
        self._checkpoint(tmp_path, ["not", "a", "mapping"])
        check_resume_dataset(str(tmp_path), "hsls09_public")
        (tmp_path / "checkpoint.json").write_text("{broken", encoding="utf-8")
        check_resume_dataset(str(tmp_path), "hsls09_public")


@pytest.fixture()
def empty_data_config(tmp_path: Path) -> Path:
    """The project's config with its raw-data folder pointed at an empty folder."""
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw = tmp_path / "no_data_here"
    raw.mkdir()
    config["paths"]["raw_data"] = str(raw)
    config["paths"]["output_base"] = str(tmp_path / "out")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _dry_run(config: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.main", "--dry-run", "--config", str(config), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _summary_value(output: str, label: str) -> str:
    for line in output.splitlines():
        if line.strip().startswith(label + ":"):
            return line.split(":", 1)[1].strip()
    raise AssertionError("no '" + label + "' line in:\n" + output[-2000:])


def _raw_name(dataset: str) -> str:
    return create_dataset_adapter(dataset).get_raw_data_filename()


class TestTheEntryPointFollowsItsSpec:
    def test_the_fixtures_are_here(self) -> None:
        assert ELS_SPEC.is_file() and HSLS_SPEC.is_file()

    def test_an_els_spec_without_the_flag_runs_on_els(self, tmp_path: Path, empty_data_config: Path) -> None:
        proc = _dry_run(empty_data_config, ["--research-spec", str(ELS_SPEC), "--output-dir", str(tmp_path / "run")])
        combined = proc.stdout + proc.stderr
        assert proc.returncode == 0, combined[-2000:]
        assert _summary_value(proc.stdout, "dataset") == "els_2002"
        raw_path = _summary_value(proc.stdout, "raw_data_path")
        assert raw_path.endswith(_raw_name("els_2002")), raw_path
        assert _raw_name("els_2002") != _raw_name("hsls09_public")
        assert _summary_value(proc.stdout, "raw_data exists") == "False"

    def test_the_flag_may_repeat_the_spec(self, tmp_path: Path, empty_data_config: Path) -> None:
        proc = _dry_run(
            empty_data_config,
            ["--dataset", "els_2002", "--research-spec", str(ELS_SPEC), "--output-dir", str(tmp_path / "run")],
        )
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-2000:]
        assert _summary_value(proc.stdout, "dataset") == "els_2002"

    def test_a_flag_that_contradicts_the_spec_stops_before_the_run_folder_is_made(
        self, tmp_path: Path, empty_data_config: Path
    ) -> None:
        proc = _dry_run(
            empty_data_config,
            ["--dataset", "hsls09_public", "--research-spec", str(ELS_SPEC), "--output-dir", str(tmp_path / "run")],
        )
        combined = proc.stdout + proc.stderr
        assert proc.returncode == 1, combined[-2000:]
        assert "DRY RUN" not in combined
        assert "'els_2002'" in combined and "'hsls09_public'" in combined
        assert "No API call has been made" in combined
        # The pipeline object makes the run folder; the refusal comes before it.
        assert not (tmp_path / "run").exists()

    def test_an_empty_flag_stops_before_the_run_folder_is_made(self, tmp_path: Path, empty_data_config: Path) -> None:
        proc = _dry_run(empty_data_config, ["--dataset", "", "--output-dir", str(tmp_path / "run")])
        combined = proc.stdout + proc.stderr
        assert proc.returncode == 1, combined[-2000:]
        assert "given with no name" in combined
        assert not (tmp_path / "run").exists()

    def test_a_resume_on_another_dataset_stops_before_anything_is_touched(
        self, tmp_path: Path, empty_data_config: Path
    ) -> None:
        run = tmp_path / "run"
        run.mkdir()
        checkpoint = run / "checkpoint.json"
        checkpoint.write_text(json.dumps({"dataset_name": "els_2002", "current_state": "ANALYZING"}), encoding="utf-8")
        before = checkpoint.read_bytes()
        proc = _dry_run(empty_data_config, ["--resume", "--output-dir", str(run)])
        combined = proc.stdout + proc.stderr
        assert proc.returncode == 1, combined[-2000:]
        assert "'els_2002'" in combined and "'hsls09_public'" in combined
        assert "DRY RUN" not in combined
        assert sorted(p.name for p in run.iterdir()) == ["checkpoint.json"]
        assert checkpoint.read_bytes() == before

    def test_an_hsls_spec_and_no_spec_are_as_before(self, tmp_path: Path, empty_data_config: Path) -> None:
        with_spec = _dry_run(empty_data_config, ["--research-spec", str(HSLS_SPEC), "--output-dir", str(tmp_path / "a")])
        assert with_spec.returncode == 0, (with_spec.stdout + with_spec.stderr)[-2000:]
        assert _summary_value(with_spec.stdout, "dataset") == "hsls09_public"
        assert _summary_value(with_spec.stdout, "raw_data_path").endswith(_raw_name("hsls09_public"))
        without = _dry_run(empty_data_config, ["--output-dir", str(tmp_path / "b")])
        assert without.returncode == 0, (without.stdout + without.stderr)[-2000:]
        assert _summary_value(without.stdout, "dataset") == "hsls09_public"
        assert _summary_value(without.stdout, "raw_data_path").endswith(_raw_name("hsls09_public"))
        assert _summary_value(without.stdout, "locked_research_spec") == "none"
