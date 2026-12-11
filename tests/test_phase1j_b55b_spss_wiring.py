"""Batch 55b, part 2: SPSS extraction wiring, step (a) admission and value_codes.

Covers:
- step (a) in ``src/registry_resolver.py`` admitting ``.sav`` and ``.zsav``
  data files, keeping compressed wrapper refusals first with the new words,
  end-to-end ``subset`` on ``.sav`` vs ``.csv``, and ``codebook.value_codes``
  validation;
- routing in ``src/data_extraction.py`` sending ``.sav`` / ``.zsav`` files to
  ``src.spss_extraction.extract_spss_input`` while leaving ``.csv`` untouched;
- every SPSS stop reaching ``DataEngineer.run`` as ``DerivedVariableError``
  before ``call_llm`` and before writing ``analytic_input.csv``, and a good
  ``.sav`` writing ``analytic_input.csv`` and ``data_manifest.json`` before
  reaching ``call_llm``;
- the undeclared like-missing stop covering source columns of derived role
  variables in ``src/spss_extraction.py``.

Synthetic registries and files only, with neutral lower-case variable names, in
temporary folders. No model call, no network, no write outside ``tmp_path``.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pandas as pd
import pyreadstat
import pytest
import yaml

from src import data_extraction
from src import registry_resolver as rr
from src import spss_extraction
from src.context import PipelineContext
from src.derived_recipes import DerivedVariableError

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


BASE: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "gen_demo/demo.sav",
    "levels": {"student": 4},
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


def run_folder(
    tmp_path: Path, content: Mapping[str, Any], name: str = "run"
) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_dump(dict(content), sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    record = {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(data).hexdigest(),
        "source": str(tmp_path / "given.yaml"),
    }
    return folder, record


def no_model_call(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("batch 55b's tests make no model call")


@pytest.fixture()
def host(tmp_path: Path, monkeypatch):
    """The project's config with the cross-run memory off; placeholders for keys."""
    from src.agents.base import BaseAgent
    from src.config import load_config
    from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
    from src.orchestrator import Orchestrator

    for name in KEY_VARIABLES:
        monkeypatch.setenv(name, PLACEHOLDER)
    monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
    monkeypatch.setattr(BaseAgent, "call_llm", no_model_call)
    monkeypatch.setattr(Orchestrator, "run", no_model_call)
    config = load_config(str(ROOT / "config.yaml"))
    config["findings_memory"]["enabled"] = False
    config["paths"]["raw_data"] = str(tmp_path / "raw")
    return config


def build(config: dict[str, Any], ctx: PipelineContext) -> Any:
    from src.orchestrator import Orchestrator

    orch = Orchestrator(ctx, config, config_path="")
    orch.findings_memory = None
    return orch


class TestStepASpssAdmission:
    @pytest.mark.parametrize(
        "name",
        ["demo.sav", "demo.zsav", "DATA.SAV", "sub/demo.Sav", "sub/DATA.ZSAV"],
    )
    def test_spss_names_admitted(self, tmp_path: Path, name: str) -> None:
        path = given_file(tmp_path, registry(data_file=name))
        assert rr.read_given(path, config=config_for(tmp_path)).name == "gen_demo"

    @pytest.mark.parametrize("name", ["demo.txt", "demo.dta"])
    def test_other_kinds_refused_with_new_words(
        self, tmp_path: Path, name: str
    ) -> None:
        path = given_file(tmp_path, registry(data_file=name))
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(path, config=config_for(tmp_path))
        expected = (
            f"The run registry {str(path)!r} names the data file {name!r}, "
            "which is not a .csv, .sav or .zsav file: this version reads no "
            "other kind. No API call has been made."
        )
        assert str(caught.value) == expected

    @pytest.mark.parametrize("name", ["demo.sav.gz", "demo.zsav.zip", "demo.csv.gz"])
    def test_compressed_files_refused_with_new_words(
        self, tmp_path: Path, name: str
    ) -> None:
        path = given_file(tmp_path, registry(data_file=name))
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(path, config=config_for(tmp_path))
        expected = (
            f"The run registry {str(path)!r} names a compressed data file "
            f"({name!r}); this version reads an uncompressed .csv, or a .sav "
            "or .zsav file (a .zsav is compressed by SPSS itself and is read). "
            "No API call has been made."
        )
        assert str(caught.value) == expected

    def test_subset_with_sav_passes_whole_start_and_csv_refused(
        self, tmp_path: Path
    ) -> None:
        config = config_for(tmp_path)
        for name, value in (("demo.sav", "USA"), ("demo.zsav", 840)):
            content = registry(data_file=name)
            content["subset"] = {"variable": "country", "value": value}
            path = given_file(tmp_path, content)
            assert rr.read_given(path, config=config).name == "gen_demo"

        csv_content = registry(data_file="demo.csv")
        csv_content["subset"] = {"variable": "country", "value": "USA"}
        csv_path = given_file(tmp_path, csv_content)
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(csv_path, config=config)
        assert str(caught.value) == (
            "A subset is read only from an SPSS file (.sav or .zsav) in this "
            "version. No API call has been made."
        )


def _with_score_codebook(codebook: dict[str, Any]) -> dict[str, Any]:
    content = registry()
    content["variables"]["predictors"]["background"][0]["codebook"] = codebook
    return content


class TestStepAValueCodes:
    @pytest.mark.parametrize(
        ("bad_value_codes", "expected_tail"),
        [
            (6, "must be a list of numbers or strings."),
            ("6", "must be a list of numbers or strings."),
            (None, "must be a list of numbers or strings."),
            ({"code": 6}, "must be a list of numbers or strings."),
            (
                [True],
                "holds True: YAML reads an unquoted yes, no, on or off as "
                "true or false, so write that code in quotes.",
            ),
            (
                [False],
                "holds False: YAML reads an unquoted yes, no, on or off as "
                "true or false, so write that code in quotes.",
            ),
            (
                [6, True],
                "holds True: YAML reads an unquoted yes, no, on or off as "
                "true or false, so write that code in quotes.",
            ),
            ([None], "must be a list of numbers or strings."),
            ([6, None], "must be a list of numbers or strings."),
            ([float("nan")], "must be a list of numbers or strings."),
            ([float("inf")], "must be a list of numbers or strings."),
            ([float("-inf")], "must be a list of numbers or strings."),
        ],
    )
    def test_invalid_value_codes_refused(
        self, tmp_path: Path, bad_value_codes: Any, expected_tail: str
    ) -> None:
        path = given_file(
            tmp_path, _with_score_codebook({"value_codes": bad_value_codes})
        )
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(path, config=config_for(tmp_path))
        expected = (
            f"The run registry {str(path)!r}: codebook.value_codes of score "
            f"{expected_tail} No API call has been made."
        )
        assert str(caught.value) == expected

    def test_invalid_value_codes_on_outcome_refused(self, tmp_path: Path) -> None:
        content = registry()
        content["variables"]["outcomes"][0]["codebook"] = {"value_codes": [True]}
        path = given_file(tmp_path, content)
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(path, config=config_for(tmp_path))
        assert str(caught.value) == (
            f"The run registry {str(path)!r}: codebook.value_codes of passed "
            "holds True: YAML reads an unquoted yes, no, on or off as true or "
            "false, so write that code in quotes. No API call has been made."
        )

    @pytest.mark.parametrize(
        ("missing_codes", "value_codes", "code_text"),
        [
            ([6.0], [6], "6"),
            ([6], [6.0], "6"),
            ([1.5], [1.5], "1.5"),
            (["ZZZ"], ["ZZZ  "], "'ZZZ'"),
            (["ZZZ  "], ["ZZZ"], "'ZZZ'"),
        ],
    )
    def test_overlapping_missing_and_value_codes_refused(
        self,
        tmp_path: Path,
        missing_codes: list[Any],
        value_codes: list[Any],
        code_text: str,
    ) -> None:
        path = given_file(
            tmp_path,
            _with_score_codebook(
                {"missing_codes": missing_codes, "value_codes": value_codes}
            ),
        )
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.read_given(path, config=config_for(tmp_path))
        expected = (
            f"The run registry {str(path)!r} lists {code_text} as both a "
            "missing code and a value code of score. No API call has been made."
        )
        assert str(caught.value) == expected

    @pytest.mark.parametrize(
        "codebook",
        [
            {"missing_codes": [99], "value_codes": [6, 1.5, "OK"]},
            {"value_codes": []},
            {"value_codes": [6]},
            {"missing_codes": "not-a-list", "value_codes": [6]},
            {"missing_codes": ["6"], "value_codes": [6]},
            {"missing_codes": [6], "value_codes": ["6"]},
        ],
    )
    def test_valid_value_codes_and_distinct_types_pass(
        self, tmp_path: Path, codebook: dict[str, Any]
    ) -> None:
        path = given_file(tmp_path, _with_score_codebook(codebook))
        assert rr.read_given(path, config=config_for(tmp_path)).name == "gen_demo"


class TestExtractAnalyticInputRouting:
    @pytest.mark.parametrize(
        ("filename", "expected_kind"),
        [("sample.sav", "sav"), ("sample.ZSAV", "zsav")],
    )
    def test_spss_routes_to_extract_spss_input(
        self,
        tmp_path: Path,
        monkeypatch,
        filename: str,
        expected_kind: str,
    ) -> None:
        seen: dict[str, Any] = {}
        sentinel = object()

        def spy_extract(**kwargs: Any) -> Any:
            seen.update(kwargs)
            return sentinel

        monkeypatch.setattr(spss_extraction, "extract_spss_input", spy_extract)

        merged_spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "merged_marker": True,
        }
        merge_calls: list[tuple[Any, Any]] = []

        def spy_merge(spec_arg: Any, locked_arg: Any) -> dict[str, Any]:
            merge_calls.append((spec_arg, locked_arg))
            return merged_spec

        monkeypatch.setattr(
            data_extraction, "merge_locked_derived_variables", spy_merge
        )

        spec = {"task_type": "prediction", "outcome_variable": "passed"}
        locked_spec = {"derived_variables": {}}
        # Deliberately give the registry a .csv name so routing must inspect raw_path.
        reg = registry(data_file="other.csv")
        fake_adapter = object()
        run_reg = {"path": "registry.yaml", "sha256": "0" * 64}
        raw_path = str(tmp_path / filename)
        out_dir = str(tmp_path / "out")

        result = data_extraction.extract_analytic_input(
            dataset_name="gen_demo",
            raw_path=raw_path,
            spec=spec,
            registry=reg,
            output_dir=out_dir,
            adapter=fake_adapter,  # type: ignore[arg-type]
            locked_spec=locked_spec,
            run_registry=run_reg,
        )

        assert result is sentinel
        assert merge_calls == [(spec, locked_spec)]
        assert seen == {
            "dataset_name": "gen_demo",
            "raw_path": raw_path,
            "kind": expected_kind,
            "spec": merged_spec,
            "registry": reg,
            "output_dir": out_dir,
            "adapter": fake_adapter,
            "run_registry": run_reg,
        }

    def test_csv_never_calls_spss_extractor(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        called: list[dict[str, Any]] = []

        def fail_spss(**kwargs: Any) -> Any:
            called.append(kwargs)
            raise AssertionError("extract_spss_input must not be called for CSV")

        monkeypatch.setattr(spss_extraction, "extract_spss_input", fail_spss)

        csv_path = tmp_path / "sample.csv"
        csv_path.write_text("passed,score\n0,1.5\n1,2.5\n", encoding="utf-8")
        # Deliberately give the registry a .sav name so routing must inspect raw_path.
        reg = registry(data_file="other.sav", levels={"student": 2})
        folder, record = run_folder(tmp_path, reg)
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": [{"variable": "score"}],
        }

        with rr.activated(folder, record):
            result = data_extraction.extract_analytic_input(
                dataset_name="gen_demo",
                raw_path=str(csv_path),
                spec=spec,
                registry=reg,
                output_dir=str(folder),
                run_registry=dict(record),
            )

        assert called == []
        assert result.n_rows == 2
        assert (folder / "analytic_input.csv").is_file()

    def test_spss_import_failure_raises_derived_variable_error(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        spec = {"task_type": "prediction", "outcome_variable": "passed"}
        reg = registry(data_file="demo.sav")
        raw_path = str(tmp_path / "demo.sav")
        out_dir = tmp_path / "out_import_fail"
        fake_adapter = object()

        monkeypatch.setitem(sys.modules, "src.spss_extraction", None)
        with pytest.raises(DerivedVariableError) as caught:
            data_extraction.extract_analytic_input(
                dataset_name="gen_demo",
                raw_path=raw_path,
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=fake_adapter,  # type: ignore[arg-type]
            )
        cause = caught.value.__cause__
        assert isinstance(cause, ImportError)
        assert str(caught.value).startswith(
            f"demo.sav could not be extracted ({type(cause).__name__}: "
        )
        assert str(caught.value).endswith(").")
        assert not out_dir.exists()

        monkeypatch.setitem(
            sys.modules,
            "src.spss_extraction",
            types.ModuleType("src.spss_extraction"),
        )
        with pytest.raises(DerivedVariableError) as caught_imp:
            data_extraction.extract_analytic_input(
                dataset_name="gen_demo",
                raw_path=raw_path,
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=fake_adapter,  # type: ignore[arg-type]
            )
        assert "demo.sav could not be extracted (ImportError: " in str(
            caught_imp.value
        )
        assert isinstance(caught_imp.value.__cause__, ImportError)
        assert not out_dir.exists()


def _base_de_registry(**changes: Any) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": "gen_demo",
        "data_file": "demo.sav",
        "levels": {"student": 4},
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
                ],
            },
        },
    }
    for key, value in changes.items():
        reg[key] = value
    return reg


def _build_de_stop_case(
    case: str, tmp_path: Path, monkeypatch
) -> tuple[Path, dict[str, Any], dict[str, Any], str]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sav_path = raw_dir / "demo.sav"
    reg = _base_de_registry()
    spec: dict[str, Any] = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": [{"variable": "score"}],
    }

    if case == "absent_role_variable":
        pyreadstat.write_sav(
            pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        return sav_path, reg, spec, "passed is not a variable of demo.sav."

    if case == "wrong_case_role_variable":
        pyreadstat.write_sav(
            pd.DataFrame({"PASSED": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        return sav_path, reg, spec, "In demo.sav, passed is spelled PASSED."

    if case == "cell_cap":
        monkeypatch.setattr(spss_extraction, "CELL_CAP", 4)
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        return (
            sav_path,
            reg,
            spec,
            "demo.sav holds 4 rows; reading 2 of its columns is 8 cells, "
            "above this version's limit of 4.",
        )

    if case == "date_column":
        dates = [datetime.date(2022, 5, day) for day in (1, 2, 3, 4)]
        pyreadstat.write_sav(
            pd.DataFrame(
                {
                    "passed": [0, 1, 0, 1],
                    "score": [1.0, 2.0, 3.0, 4.0],
                    "taken_on": dates,
                }
            ),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"].append(
            {"name": "taken_on", "type": "categorical", "wave": "start"}
        )
        spec["predictor_set"].append({"variable": "taken_on"})
        return sav_path, reg, spec, "taken_on is a date or time in demo.sav"

    if case == "value_code_declared_missing":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 6.0, 4.0]}),
            str(sav_path),
            missing_ranges={"score": [{"lo": 6, "hi": 6}]},
        )
        reg["variables"]["predictors"]["background"][0]["codebook"] = {
            "value_codes": [6]
        }
        return (
            sav_path,
            reg,
            spec,
            "The registry lists 6 as a value code of score, "
            "but demo.sav declares it as missing.",
        )

    if case == "empty_subset":
        pyreadstat.write_sav(
            pd.DataFrame(
                {
                    "passed": [0, 1, 0, 1],
                    "score": [1.0, 2.0, 3.0, 4.0],
                    "country": ["FRA", "FRA", "DEU", "DEU"],
                }
            ),
            str(sav_path),
        )
        reg["subset"] = {"variable": "country", "value": "USA"}
        return (
            sav_path,
            reg,
            spec,
            "The subset country = USA holds no row of demo.sav.",
        )

    if case == "levels_student_mismatch":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        reg["levels"] = {"student": 99}
        return (
            sav_path,
            reg,
            spec,
            "The extract holds 4 rows, and the registry's levels.student is 99.",
        )

    if case == "undeclared_like_missing_role":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 99, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
            variable_value_labels={
                "passed": {0: "No", 1: "Yes", 99: "No Response"}
            },
        )
        return (
            sav_path,
            reg,
            spec,
            "passed holds 1 cells at 99 ('No Response'), which demo.sav does "
            "not declare as missing and the registry does not list.",
        )

    if case == "not_an_spss_file":
        sav_path.write_bytes(b"not an spss file\n")
        return sav_path, reg, spec, "demo.sav could not be read ("

    if case == "text_treatment":
        pyreadstat.write_sav(
            pd.DataFrame(
                {
                    "passed": [0, 1, 0, 1],
                    "score": [1.0, 2.0, 3.0, 4.0],
                    "arm": ["ctrl", "trt", "ctrl", "trt"],
                }
            ),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"].append(
            {"name": "arm", "type": "categorical", "wave": "start"}
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "passed",
            "treatment": {"variable": "arm"},
            "predictor_set": [{"variable": "score"}],
        }
        return (
            sav_path,
            reg,
            spec,
            "arm, the treatment, is text in demo.sav; "
            "this version counts a treatment only from numbers.",
        )

    if case == "wrong_kind_number_for_text":
        pyreadstat.write_sav(
            pd.DataFrame(
                {
                    "passed": [0, 1, 0, 1],
                    "score": [1.0, 2.0, 3.0, 4.0],
                    "country": ["USA", "FRA", "DEU", "USA"],
                }
            ),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"].append(
            {
                "name": "country",
                "type": "categorical",
                "wave": "start",
                "codebook": {"missing_codes": [99]},
            }
        )
        spec["predictor_set"].append({"variable": "country"})
        return (
            sav_path,
            reg,
            spec,
            "The registry lists 99 as a missing code of country, "
            "whose values in demo.sav are text.",
        )

    if case == "wrong_kind_text_for_number":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"][0]["codebook"] = {
            "missing_codes": ["99"]
        }
        return (
            sav_path,
            reg,
            spec,
            "The registry lists '99' as a missing code of score, "
            "whose values in demo.sav are numbers.",
        )

    if case == "number_rows_none":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        real_read_sav = pyreadstat.read_sav

        def spy_no_rows(*args: Any, **kwargs: Any) -> Any:
            df, meta = real_read_sav(*args, **kwargs)
            if kwargs.get("metadataonly"):
                meta = SimpleNamespace(
                    column_names=meta.column_names,
                    number_rows=None,
                    readstat_variable_types=meta.readstat_variable_types,
                    original_variable_types=meta.original_variable_types,
                    missing_ranges=meta.missing_ranges,
                    variable_value_labels=meta.variable_value_labels,
                )
            return df, meta

        monkeypatch.setattr(pyreadstat, "read_sav", spy_no_rows)
        return (
            sav_path,
            reg,
            spec,
            "demo.sav does not say how many rows it holds, so it is not read.",
        )

    if case == "derived_recipe_error":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        recipe = {
            "version": 1,
            "kind": "recode",
            "input_values": {"1": 0, "2": 1},
            "sentinels": [],
            "output_labels": {"0": "Low", "1": "High"},
            "missing_rule": "NA when source is NA",
        }
        reg["derived_variables"] = {
            "high_score": {
                "type": "binary",
                "source_columns": ["score"],
                "recipe": recipe,
                "codebook": {"variable": "score"},
            },
        }
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": [{"variable": "high_score"}],
            "derived_variables": [
                {
                    "name": "high_score",
                    "type": "binary",
                    "source_columns": ["score"],
                    "recipe": recipe,
                },
            ],
        }
        return (
            sav_path,
            reg,
            spec,
            "The derived variable high_score could not be built from "
            "demo.sav: RecipeError: ",
        )

    if case == "unusable_derived_declarations":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        spec["derived_variables"] = [
            {
                "name": "high_score",
                "type": "binary",
                "source_columns": ["score"],
                "recipe": {
                    "version": 1,
                    "kind": "threshold",
                    "operator": "gt",
                    "value": 2,
                    "sentinels": [],
                    "output_labels": {"0": "Low", "1": "High"},
                    "missing_rule": "NA when source is NA",
                },
            },
        ]
        return sav_path, reg, spec, "derived-variable declarations are not usable"

    if case == "catch_all":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )

        def explode(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("boom")

        monkeypatch.setattr(spss_extraction, "collect_variables", explode)
        return (
            sav_path,
            reg,
            spec,
            "demo.sav could not be extracted (RuntimeError: boom).",
        )

    if case == "codebook_not_a_list":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"][0]["codebook"] = {
            "missing_codes": "NA"
        }
        return (
            sav_path,
            reg,
            spec,
            "The registry's codebook.missing_codes of score is not a list of codes.",
        )

    if case == "code_in_both_lists":
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        reg["variables"]["predictors"]["background"][0]["codebook"] = {
            "missing_codes": [95],
            "value_codes": [95],
        }
        return (
            sav_path,
            reg,
            spec,
            "The registry lists 95 as both a missing code and a value code of score.",
        )

    raise AssertionError(f"unknown stop case: {case}")


class TestDataEngineerSpss:
    @pytest.mark.parametrize(
        "case",
        [
            "absent_role_variable",
            "wrong_case_role_variable",
            "cell_cap",
            "date_column",
            "value_code_declared_missing",
            "empty_subset",
            "levels_student_mismatch",
            "undeclared_like_missing_role",
            "not_an_spss_file",
            "text_treatment",
            "wrong_kind_number_for_text",
            "wrong_kind_text_for_number",
            "number_rows_none",
            "derived_recipe_error",
            "unusable_derived_declarations",
            "catch_all",
            "codebook_not_a_list",
            "code_in_both_lists",
        ],
    )
    def test_every_spss_stop_happens_before_call_llm(
        self, tmp_path: Path, host: dict[str, Any], monkeypatch, case: str
    ) -> None:
        sav_path, reg, spec, expected_words = _build_de_stop_case(
            case, tmp_path, monkeypatch
        )
        folder, record = run_folder(tmp_path, reg)
        called: list[str] = []

        def fake_call_llm(user_message: str, *_args: Any, **_kwargs: Any) -> Any:
            called.append(user_message)
            raise AssertionError("call_llm reached")

        with rr.activated(folder, record):
            ctx = PipelineContext(
                dataset_name="gen_demo",
                raw_data_path=str(sav_path),
                output_dir=str(folder),
                run_registry=dict(record),
            )
            orch = build(host, ctx)
            orch.data_engineer.load_registry = lambda: copy.deepcopy(reg)
            orch.data_engineer.call_llm = fake_call_llm
            with pytest.raises(DerivedVariableError) as caught:
                orch.data_engineer.run(research_spec=spec)

        assert expected_words in str(caught.value)
        assert any(expected_words in err for err in ctx.errors)
        assert called == []
        assert not (folder / "analytic_input.csv").exists()
        assert not (folder / "data_manifest.json").exists()

    def test_good_sav_writes_extract_and_reaches_call_llm(
        self, tmp_path: Path, host: dict[str, Any]
    ) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        sav_path = raw_dir / "demo.sav"
        pyreadstat.write_sav(
            pd.DataFrame({"passed": [0, 1, 0, 1], "score": [1.0, 2.0, 3.0, 4.0]}),
            str(sav_path),
        )
        reg = _base_de_registry()
        folder, record = run_folder(tmp_path, reg)
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": [{"variable": "score"}],
        }
        called: list[str] = []

        def fake_call_llm(user_message: str, *_args: Any, **_kwargs: Any) -> Any:
            called.append(user_message)
            raise AssertionError("call_llm reached")

        with rr.activated(folder, record):
            ctx = PipelineContext(
                dataset_name="gen_demo",
                raw_data_path=str(sav_path),
                output_dir=str(folder),
                run_registry=dict(record),
            )
            orch = build(host, ctx)
            orch.data_engineer.load_registry = lambda: copy.deepcopy(reg)
            orch.data_engineer.call_llm = fake_call_llm
            with pytest.raises(AssertionError, match="call_llm reached"):
                orch.data_engineer.run(research_spec=spec)

        assert len(called) == 1
        assert "analytic_input.csv" in called[0]
        assert (folder / "analytic_input.csv").is_file()
        manifest_path = folder / "data_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["source_kind"] == "sav"
        assert manifest["n_rows"] == 4
        assert manifest["registry_sha256"] == record["sha256"]


def _derived_treatment_inputs(
    tmp_path: Path, *, allow_value_code: bool
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sav_path = raw_dir / "demo.sav"
    pyreadstat.write_sav(
        pd.DataFrame(
            {
                "passed": [0, 1, 0, 1],
                "hours": [2.0, 6.0, 3.0, 99.0],
                "score": [10.0, 20.0, 30.0, 40.0],
            }
        ),
        str(sav_path),
        variable_value_labels={"hours": {99: "No Response"}},
    )
    hours_entry: dict[str, Any] = {
        "name": "hours",
        "type": "continuous",
        "wave": "start",
    }
    if allow_value_code:
        hours_entry["codebook"] = {"value_codes": [99]}
    recipe: dict[str, Any] = {
        "version": 1,
        "kind": "threshold",
        "operator": "ge",
        "value": 5,
        "sentinels": [],
        "output_labels": {"0": "Below 5", "1": "5 or more"},
        "missing_rule": "NA when source is NA",
    }
    reg = _base_de_registry()
    reg["variables"]["predictors"]["background"].append(hours_entry)
    reg["derived_variables"] = {
        "high_hours": {
            "type": "binary",
            "source_columns": ["hours"],
            "recipe": recipe,
            "codebook": {"variable": "hours"},
        },
    }
    spec: dict[str, Any] = {
        "task_type": "causal_soo",
        "outcome_variable": "passed",
        "treatment": {"variable": "high_hours"},
        "predictor_set": [{"variable": "score"}],
        "derived_variables": [
            {
                "name": "high_hours",
                "type": "binary",
                "source_columns": ["hours"],
                "recipe": recipe,
            },
        ],
    }
    return sav_path, reg, spec


class TestDerivedRoleSourceStop:
    def test_derived_treatment_source_undeclared_like_missing_stops(
        self, tmp_path: Path
    ) -> None:
        sav_path, reg, spec = _derived_treatment_inputs(
            tmp_path, allow_value_code=False
        )
        folder, record = run_folder(tmp_path, reg)

        with rr.activated(folder, record):
            with pytest.raises(spss_extraction.SpssExtractionStop) as caught:
                data_extraction.extract_analytic_input(
                    dataset_name="gen_demo",
                    raw_path=str(sav_path),
                    spec=spec,
                    registry=reg,
                    output_dir=str(folder),
                    run_registry=dict(record),
                )

        message = str(caught.value)
        assert not message.startswith("derived-variable declarations are not usable")
        assert (
            "hours holds 1 cells at 99 ('No Response'), which demo.sav does "
            "not declare as missing and the registry does not list."
        ) in message
        assert not (folder / "analytic_input.csv").exists()

    def test_derived_treatment_source_with_value_codes_runs(
        self, tmp_path: Path
    ) -> None:
        sav_path, reg, spec = _derived_treatment_inputs(
            tmp_path, allow_value_code=True
        )
        folder, record = run_folder(tmp_path, reg)

        with rr.activated(folder, record):
            result = data_extraction.extract_analytic_input(
                dataset_name="gen_demo",
                raw_path=str(sav_path),
                spec=spec,
                registry=reg,
                output_dir=str(folder),
                run_registry=dict(record),
            )

        assert result.n_rows == 4
        assert "high_hours" in result.derived
        written = pd.read_csv(folder / "analytic_input.csv")
        assert list(written["hours"]) == [2.0, 6.0, 3.0, 99.0]
        assert [int(v) for v in written["high_hours"]] == [0, 1, 0, 1]
        manifest = json.loads(
            (folder / "data_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["columns"]["hours"]["value_codes"] == {"99": "No Response"}
