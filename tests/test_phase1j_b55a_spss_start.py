"""Batch 55a: SPSS file helpers, stage-0 preflight branch and step (a) refusals.

Covers ``src/spss_files.py`` (``spss_kind`` and ``sav_header``), the SPSS branch
and preserved CSV behaviour of ``stage0_preflight_report`` in
``src/orchestrator.py``, and the new step (a) refusals in
``src/registry_resolver.py`` (single data file only, optional single-variable
single-value ``subset``, and refusal order).

Synthetic registries and files only, with neutral lower-case variable names, in
temporary folders. No model call, no network, no write outside ``tmp_path``.
"""
from __future__ import annotations

import ast
import copy
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyreadstat
import pytest
import yaml

from src import orchestrator, preflight
from src import registry_resolver as rr

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails (the note's point 4)."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


BASE: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "gen_demo/demo.csv",
    "levels": {"student": 40},
    "temporal_order": ["start", "end"],
    "survey_design": {
        "replicate_weights": {"available": False, "reason": "the file has none"},
    },
    "missingness": {"sentinel_codes_or_labels": [-9, "Missing"]},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary", "wave": "end"}],
        "predictors": {
            "background": [
                {"name": "score", "type": "continuous", "wave": "start"},
                {"name": "group", "type": "categorical", "wave": "start"},
            ],
        },
    },
}


def registry(**changes: Any) -> dict[str, Any]:
    content = copy.deepcopy(BASE)
    for key, value in changes.items():
        if value is None:
            content.pop(key, None)
        else:
            content[key] = value
    return content


def config_for(tmp_path: Path) -> dict[str, Any]:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    hand = tmp_path / "hand_written"
    (hand / "datasets").mkdir(parents=True, exist_ok=True)
    return {"paths": {"raw_data": str(raw), "data_registry": str(hand)}}


def given_file(tmp_path: Path, content: Any) -> Path:
    path = tmp_path / "given" / "registry_in.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def refusal(tmp_path: Path, content: Any) -> str:
    path = given_file(tmp_path, content)
    with pytest.raises(rr.RunRegistryError) as caught:
        rr.read_given(path, config=config_for(tmp_path))
    message = str(caught.value)
    assert message.endswith("No API call has been made."), message
    return message


def _stage0_inputs(
    tmp_path: Path,
    raw_path: Path,
    *,
    spec: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], SimpleNamespace]:
    reg_dir = tmp_path / "data_registry"
    datasets_dir = reg_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    reg = copy.deepcopy(BASE)
    reg["data_file"] = raw_path.name
    (datasets_dir / "gen_demo.yaml").write_text(
        yaml.safe_dump(reg, sort_keys=False),
        encoding="utf-8",
    )
    config = {
        "paths": {
            "data_registry": str(reg_dir),
            "raw_data": str(raw_path.parent),
        },
        "sandbox": {"enabled": False},
        "review_gate": {"enabled": False},
    }
    ctx = SimpleNamespace(
        dataset_name="gen_demo",
        raw_data_path=str(raw_path),
        task_type="prediction",
        research_spec=spec,
        locked_research_spec=None,
        run_registry=None,
        output_dir=str(tmp_path / "out"),
    )
    return config, ctx


class TestSpssFiles:
    def test_spss_kind(self) -> None:
        from src.spss_files import spss_kind

        assert spss_kind("a.sav") == "sav"
        assert spss_kind("b.zsav") == "zsav"
        assert spss_kind("DATA.SAV") == "sav"
        assert spss_kind("DATA.ZSAV") == "zsav"
        assert spss_kind(Path("folder/sub.sav")) == "sav"
        assert spss_kind("c.csv") is None
        assert spss_kind("d.sav.gz") is None
        assert spss_kind("d.zsav.gz") is None
        assert spss_kind("") is None
        assert spss_kind(None) is None

    def test_sav_header_reads_sav_and_zsav(self, tmp_path: Path) -> None:
        from src.spss_files import sav_header

        sav_path = tmp_path / "sample.sav"
        zsav_path = tmp_path / "sample.zsav"
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1], "score": [10.0, 20.0], "group": ["a", "b"]}),
            str(sav_path),
        )
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [1, 0], "score": [30.0, 40.0], "level": [1, 2]}),
            str(zsav_path),
            compress=True,
        )
        assert sav_header(sav_path) == ["passed", "score", "group"]
        assert sav_header(str(sav_path)) == ["passed", "score", "group"]
        assert sav_header(zsav_path) == ["passed", "score", "level"]
        assert sav_header(str(zsav_path)) == ["passed", "score", "level"]

    def test_sav_header_uses_metadataonly_and_user_missing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from src.spss_files import sav_header

        sav_path = tmp_path / "meta.sav"
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1], "score": [1.0, 2.0]}),
            str(sav_path),
        )
        calls: list[dict[str, Any]] = []
        real_read_sav = pyreadstat.read_sav

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return real_read_sav(*args, **kwargs)

        monkeypatch.setattr(pyreadstat, "read_sav", spy)
        assert sav_header(sav_path) == ["passed", "score"]
        assert len(calls) == 1
        assert calls[0].get("metadataonly") is True
        assert calls[0].get("user_missing") is True

    def test_pyreadstat_is_lazy_and_dataset_reader_not_imported(self, monkeypatch) -> None:
        source = (ROOT / "src" / "spss_files.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Import):
                assert all(alias.name != "pyreadstat" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "pyreadstat"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("dataset_reader" not in alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "dataset_reader" not in module
                assert all(alias.name != "dataset_reader" for alias in node.names)

        monkeypatch.setitem(sys.modules, "pyreadstat", None)
        from src.spss_files import spss_kind

        assert spss_kind("c.csv") is None
        assert spss_kind("a.sav") == "sav"


class TestStepARefusals:
    def test_absent_or_blank_data_file_keeps_existing_words(self, tmp_path: Path) -> None:
        assert "names no data_file" in refusal(tmp_path, registry(data_file=None))
        assert "names no data_file" in refusal(tmp_path, registry(data_file="   "))

    @pytest.mark.parametrize(
        "data_file",
        [
            ["a.csv", "b.csv"],
            [],
            {"student": "a.csv", "school": "b.csv"},
            {},
        ],
    )
    def test_list_or_mapping_data_file_is_refused(
        self, tmp_path: Path, data_file: Any
    ) -> None:
        expected = (
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet. No API call has been made."
        )
        assert refusal(tmp_path, registry(data_file=data_file)) == expected

    def test_spss_suffixes_admitted_and_compressed_check_kept(
        self, tmp_path: Path
    ) -> None:
        config = config_for(tmp_path)
        for name in ("demo.sav", "demo.zsav"):
            path = given_file(tmp_path, registry(data_file=name))
            assert rr.read_given(path, config=config).name == "gen_demo"
        assert "names a compressed data file" in refusal(
            tmp_path, registry(data_file="demo.csv.gz")
        )

    def test_absent_subset_is_allowed(self, tmp_path: Path) -> None:
        path = given_file(tmp_path, registry())
        assert rr.read_given(path, config=config_for(tmp_path)).name == "gen_demo"

    @pytest.mark.parametrize(
        "bad_subset",
        [
            None,
            "USA",
            ["country", "USA"],
            123,
            {},
            {"variable": "country"},
            {"value": "USA"},
            {"variable": "country", "value": "USA", "extra": 1},
            {"variable": "", "value": "USA"},
            {"variable": "   ", "value": "USA"},
            {"variable": None, "value": "USA"},
            {"variable": 10, "value": "USA"},
            {"variable": ["country"], "value": "USA"},
        ],
    )
    def test_bad_subset_shape_or_variable_is_refused(
        self, tmp_path: Path, bad_subset: Any
    ) -> None:
        content = registry()
        content["subset"] = bad_subset
        expected = (
            "The run registry's subset is not one variable and one value: "
            "write subset: {variable: <name>, value: <one value>}. "
            "No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    @pytest.mark.parametrize(
        "values",
        [
            ["USA", "FRA"],
            ["USA"],
            [],
        ],
    )
    def test_subset_list_value_is_refused(
        self, tmp_path: Path, values: list[str]
    ) -> None:
        content = registry()
        content["subset"] = {"variable": "country", "value": values}
        expected = (
            "A subset of several values (several countries stacked) is not "
            "supported yet. No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    @pytest.mark.parametrize(
        "bad_value",
        [
            True,
            False,
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
            {"code": "USA"},
        ],
    )
    def test_subset_invalid_value_type_is_refused(
        self, tmp_path: Path, bad_value: Any
    ) -> None:
        content = registry()
        content["subset"] = {"variable": "country", "value": bad_value}
        expected = (
            "The run registry's subset value must be one string or one finite "
            "number. No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    @pytest.mark.parametrize("blank_value", ["", "   "])
    def test_subset_blank_value_is_refused(
        self, tmp_path: Path, blank_value: str
    ) -> None:
        content = registry()
        content["subset"] = {"variable": "country", "value": blank_value}
        expected = (
            "The run registry's subset value is empty: a subset names one value. "
            "No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    @pytest.mark.parametrize(
        ("data_file", "value"),
        [
            ("demo.csv", "USA"),
            ("DEMO.CSV", 840),
            ("demo.csv", 1.5),
        ],
    )
    def test_subset_on_csv_is_refused(
        self, tmp_path: Path, data_file: str, value: Any
    ) -> None:
        content = registry(data_file=data_file)
        content["subset"] = {"variable": "country", "value": value}
        expected = (
            "A subset is read only from an SPSS file (.sav or .zsav) in this "
            "version. No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    @pytest.mark.parametrize(
        ("data_file", "subset"),
        [
            (["a.csv", "b.csv"], "not-a-mapping"),
            (["a.csv", "b.csv"], {"variable": "country", "value": ["USA", "FRA"]}),
            (["a.csv", "b.csv"], {"variable": "country", "value": "USA"}),
            ({"a": "a.csv", "b": "b.csv"}, {"variable": "country", "value": True}),
        ],
    )
    def test_data_file_checked_before_subset(
        self, tmp_path: Path, data_file: Any, subset: Any
    ) -> None:
        content = registry(data_file=data_file)
        content["subset"] = subset
        expected = (
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet. No API call has been made."
        )
        assert refusal(tmp_path, content) == expected

    def test_check_subset_allows_valid_subset_on_spss_files(self) -> None:
        for data_file, value in (
            ("pisa.sav", "USA"),
            ("PISA.ZSAV", 840),
            ("pisa.sav", 1.5),
        ):
            rr.check_subset(
                {"data_file": data_file, "subset": {"variable": "country", "value": value}}
            )


class TestStage0Preflight:
    def test_valid_sav_gives_no_spec_problem(self, tmp_path: Path) -> None:
        sav_path = tmp_path / "raw" / "demo.sav"
        sav_path.parent.mkdir(parents=True, exist_ok=True)
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1], "score": [1.5, 2.5], "group": ["a", "b"]}),
            str(sav_path),
        )
        spec = {"outcome_variable": "passed", "predictor_set": ["score", "group"]}
        config, ctx = _stage0_inputs(tmp_path, sav_path, spec=spec)

        report = orchestrator.stage0_preflight_report(config, ctx, check_docker=False)

        assert not any(p.component == "data_file" for p in report.problems)
        assert not any("spec" in p.component.lower() for p in report.problems)
        assert not any(
            name in p.detail
            for p in report.problems
            for name in ("passed", "score", "group")
        )
        assert "spec_variables" in report.checked

    @pytest.mark.parametrize(
        ("filename", "compress"),
        [("demo.sav", False), ("demo.zsav", True)],
    )
    def test_valid_spss_header_reaches_run_preflight(
        self, tmp_path: Path, monkeypatch, filename: str, compress: bool
    ) -> None:
        sav_path = tmp_path / "raw" / filename
        sav_path.parent.mkdir(parents=True, exist_ok=True)
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1], "score": [1.5, 2.5], "group": ["a", "b"]}),
            str(sav_path),
            compress=compress,
        )
        config, ctx = _stage0_inputs(tmp_path, sav_path)
        seen: dict[str, Any] = {}

        def spy_preflight(*_args: Any, **kwargs: Any) -> preflight.Preflight:
            seen.update(kwargs)
            return preflight.Preflight()

        monkeypatch.setattr(preflight, "run_preflight", spy_preflight)
        report = orchestrator.stage0_preflight_report(config, ctx, check_docker=False)

        assert seen["raw_header"] == ["passed", "score", "group"]
        assert report.problems == []

    def test_unreadable_sav_reports_data_file_problem(self, tmp_path: Path) -> None:
        from src.spss_files import sav_header

        bad_path = tmp_path / "raw" / "x.sav"
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        bad_path.write_bytes(b"not an spss file\n")
        with pytest.raises(Exception) as direct_error:
            sav_header(bad_path)
        expected_error_name = type(direct_error.value).__name__

        config, ctx = _stage0_inputs(tmp_path, bad_path)
        report = orchestrator.stage0_preflight_report(config, ctx, check_docker=False)

        data_problems = [p for p in report.problems if p.component == "data_file"]
        assert len(data_problems) == 1
        prob = data_problems[0]
        assert prob.blocking is True
        assert prob.detail == (
            f"The data file x.sav could not be read as an SPSS file ({expected_error_name})."
        )
        assert report.ok is False

    def test_missing_pyreadstat_reports_data_file_problem(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        sav_path = tmp_path / "raw" / "x.sav"
        sav_path.parent.mkdir(parents=True, exist_ok=True)
        sav_path.write_bytes(b"placeholder")
        config, ctx = _stage0_inputs(tmp_path, sav_path)
        seen: dict[str, Any] = {}

        def spy_preflight(*_args: Any, **kwargs: Any) -> preflight.Preflight:
            seen.update(kwargs)
            return preflight.Preflight()

        monkeypatch.setattr(preflight, "run_preflight", spy_preflight)
        monkeypatch.setitem(sys.modules, "pyreadstat", None)

        report = orchestrator.stage0_preflight_report(config, ctx, check_docker=False)

        assert seen["raw_header"] is None
        assert len(report.problems) == 1
        prob = report.problems[0]
        assert prob.component == "data_file"
        assert prob.blocking is True
        assert prob.detail == (
            "The data file x.sav could not be read as an SPSS file (ModuleNotFoundError)."
        )

    def test_csv_header_reaches_run_preflight(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        csv_path = tmp_path / "raw" / "demo.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text("passed,score,group\n0,1.5,a\n", encoding="utf-8")
        config, ctx = _stage0_inputs(tmp_path, csv_path)
        seen: dict[str, Any] = {}

        def spy_preflight(*_args: Any, **kwargs: Any) -> preflight.Preflight:
            seen.update(kwargs)
            return preflight.Preflight()

        monkeypatch.setattr(preflight, "run_preflight", spy_preflight)
        monkeypatch.setitem(sys.modules, "pyreadstat", None)

        report = orchestrator.stage0_preflight_report(config, ctx, check_docker=False)

        assert seen["raw_header"] == ["passed", "score", "group"]
        assert report.problems == []

    def test_csv_read_error_adds_no_data_file_problem(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        csv_path = tmp_path / "raw" / "demo.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text("passed,score\n0,1.5\n", encoding="utf-8")
        config, ctx = _stage0_inputs(tmp_path, csv_path)
        seen: dict[str, Any] = {}
        messages: list[str] = []

        def broken_reader(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("csv broken")

        def spy_preflight(*_args: Any, **kwargs: Any) -> preflight.Preflight:
            seen.update(kwargs)
            return preflight.Preflight()

        monkeypatch.setattr(csv, "reader", broken_reader)
        monkeypatch.setattr(preflight, "run_preflight", spy_preflight)

        report = orchestrator.stage0_preflight_report(
            config, ctx, log=messages.append, check_docker=False
        )

        assert seen["raw_header"] is None
        assert not any(p.component == "data_file" for p in report.problems)
        assert report.problems == []
        assert any("Preflight inputs unavailable" in msg for msg in messages)
