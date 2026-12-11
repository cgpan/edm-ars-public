"""Batch 55b part 1: deterministic SPSS (.sav / .zsav) extraction.

Tests ``src/spss_extraction.py`` directly using synthetic SPSS files written
with ``pyreadstat.write_sav`` inside ``tmp_path``, small dict registries, and
``GeneratedDatasetAdapter``. No model call, no network, no write outside
``tmp_path``, and no HSLS-like variable names.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyreadstat
import pytest

from src import registry_resolver as rr
from src import spss_extraction as se
from src.dataset_adapter import GeneratedDatasetAdapter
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
        pytest.fail(
            "this test left a run registry active (run folder " + left.run_dir + ")"
        )


def _sav(
    path: Path,
    columns: dict[str, list[Any]],
    *,
    labels: dict[str, str] | None = None,
    measure: dict[str, str] | None = None,
    formats: dict[str, str] | None = None,
    value_labels: dict[str, dict[Any, str]] | None = None,
    missing: dict[str, list[Any]] | None = None,
    compress: bool = False,
) -> Path:
    pyreadstat.write_sav(
        pd.DataFrame(columns),
        str(path),
        column_labels=labels or None,
        variable_measure=measure or None,
        variable_format=formats or None,
        variable_value_labels=value_labels or None,
        missing_ranges=missing or None,
        compress=compress,
    )
    return path


def _registry(
    *,
    name: str = "gen_spss",
    data_file: str = "sample.sav",
    n_students: int = 6,
    variables: dict[str, Any] | None = None,
    subset: dict[str, Any] | None = None,
    survey_design: dict[str, Any] | None = None,
    derived_variables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "data_file": data_file,
        "levels": {"student": n_students},
        "survey_design": survey_design
        if survey_design is not None
        else {"replicate_weights": {"available": False}},
        "variables": variables
        if variables is not None
        else {
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {"name": "group", "type": "categorical"},
                ],
            },
        },
    }
    if subset is not None:
        reg["subset"] = subset
    if derived_variables is not None:
        reg["derived_variables"] = derived_variables
    return reg


def _adapter(reg: dict[str, Any]) -> GeneratedDatasetAdapter:
    return GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32)


def _run(
    raw: Path,
    *,
    kind: str = "sav",
    spec: dict[str, Any],
    reg: dict[str, Any],
    out_dir: Path,
    run_registry: dict[str, Any] | None = None,
):
    return se.extract_spss_input(
        dataset_name=reg["name"],
        raw_path=str(raw),
        kind=kind,
        spec=copy.deepcopy(spec),
        registry=copy.deepcopy(reg),
        output_dir=str(out_dir),
        adapter=_adapter(reg),
        run_registry=run_registry,
    )


def test_module_imports_no_top_level_pyreadstat_or_dataset_reader() -> None:
    source = (ROOT / "src" / "spss_extraction.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "pyreadstat"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "pyreadstat"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "dataset_reader" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "dataset_reader" not in (node.module or "")

    assert "DATE" in se.DATE_FORMATS
    assert "DATETIME" in se.DATE_FORMATS
    assert "WKDAY" not in se.DATE_FORMATS
    assert "MONTH" not in se.DATE_FORMATS
    assert issubclass(se.SpssExtractionStop, DerivedVariableError)


@pytest.mark.parametrize(
    ("kind", "compress", "run_registry"),
    [
        ("sav", False, None),
        ("zsav", True, {"sha256": "cd" * 32}),
    ],
)
def test_good_sav_and_zsav_extract_and_manifest_key_order(
    tmp_path: Path,
    kind: str,
    compress: bool,
    run_registry: dict[str, Any] | None,
) -> None:
    raw = _sav(
        tmp_path / f"sample.{kind}",
        {
            "passed": [0, 1, 1, 0, 1, 0],
            "score": [50.0, 62.5, 75.0, 41.0, 88.0, 12.0],
            "group": ["alpha", "beta", "alpha", "gamma", "beta", "alpha"],
            "extra": [1, 2, 3, 4, 5, 6],
        },
        compress=compress,
    )
    reg = _registry(
        name=f"gen_{kind}",
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous", "range": [0, 100]},
                    {"name": "group", "type": "categorical"},
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "group"],
    }
    out_dir = tmp_path / f"out_{kind}"
    result = _run(raw, kind=kind, spec=spec, reg=reg, out_dir=out_dir, run_registry=run_registry)

    assert result.n_rows == 6
    assert result.n_columns == 3
    assert result.columns == ["group", "passed", "score"]
    assert result.derived == []
    assert result.missing == {"group": 0, "passed": 0, "score": 0}

    df = pd.read_csv(result.path)
    assert list(df.columns) == ["group", "passed", "score"]
    assert df["group"].tolist() == ["alpha", "beta", "alpha", "gamma", "beta", "alpha"]
    assert df["passed"].tolist() == [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    assert df["score"].tolist() == [50.0, 62.5, 75.0, 41.0, 88.0, 12.0]

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    expected_keys = [
        "dataset",
        "source_path",
        "source_sha256",
        "source_kind",
        "source_columns",
        "n_rows",
        "n_columns",
        "columns",
        "derived_variables",
        "derived",
        "spec_variables",
        "brr",
        "missing_rule_declared",
        "undeclared_like_missing_rule",
        "file_value_labels",
        "file_value_labels_left_out",
        "created",
    ]
    if run_registry:
        expected_keys.append("registry_sha256")
    assert list(manifest.keys()) == expected_keys
    assert manifest["source_kind"] == kind
    assert manifest["source_path"] == os.path.abspath(str(raw))
    assert manifest["source_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert manifest["source_columns"] == 4
    assert manifest["missing_rule_declared"] == se.MISSING_RULE_DECLARED
    assert manifest["undeclared_like_missing_rule"] == se.UNDECLARED_LIKE_MISSING_RULE
    assert manifest["undeclared_like_missing_rule"] == (
        "A code the data file labels like missing (a label that holds "
        "MISSING, INVALID, OMITTED, NOT APPLICABLE, NOT REACHED, VALID SKIP, "
        "NO RESPONSE or NOT ADMINISTERED, in any case), but does not declare "
        "as missing, and that the variable's own registry entry does not "
        "list, stayed a value and is counted by column under "
        "undeclared_like_missing; in a role variable, or in a source of a "
        "derived role variable, it stopped the run. A label outside these "
        "words is not seen, and a real value whose label holds one of them "
        "is counted as one. A blank text value is never counted here: it is "
        "no value, whatever its label."
    )
    if run_registry:
        assert manifest["registry_sha256"] == "cd" * 32

    assert "missing_labels" not in manifest
    assert "missing_sentinels_continuous" not in manifest
    assert "missing_rule_numeric" not in manifest
    for col_entry in manifest["columns"].values():
        assert "reserved_below" not in col_entry


def test_declared_values_ranges_and_text_missing(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "declared.sav",
        {
            "passed": [0, 1, 1, 0, 1, 0],
            "item": [1.0, 2.0, 97.0, 3.0, 99.0, 98.0],
            "score": [500.0, 9997.0, 610.0, 9999.0, 420.0, 9996.0],
            "neg": [10.0, -5.0, 20.0, -1.0, -5.0, 0.0],
            "code": ["a", "ZZZ", "b", "", "c", "ZZZ"],
        },
        missing={
            "item": [98.0, 99.0],
            "score": [{"lo": 9996.0, "hi": 9999.0}],
            "neg": [{"lo": float("-inf"), "hi": -1.0}],
            "code": ["ZZZ"],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "item", "type": "categorical"},
                    {"name": "score", "type": "continuous"},
                    {"name": "neg", "type": "continuous"},
                    {"name": "code", "type": "categorical"},
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["item", "score", "neg", "code"],
    }
    result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out")

    df = pd.read_csv(result.path)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    cols = manifest["columns"]

    assert result.missing == {"code": 3, "item": 2, "neg": 3, "passed": 0, "score": 3}

    assert cols["item"]["n_missing"] == 2
    assert cols["item"]["declared_missing"] == {"values": [98, 99], "ranges": []}
    assert cols["item"]["reserved_code_cells"] == {"98": 1, "99": 1}
    assert df["item"].dropna().tolist() == [1.0, 2.0, 97.0, 3.0]

    assert cols["score"]["n_missing"] == 3
    assert cols["score"]["declared_missing"] == {
        "values": [],
        "ranges": [[9996, 9999]],
    }
    assert cols["score"]["reserved_code_cells"] == {"9996": 1, "9997": 1, "9999": 1}
    assert df["score"].dropna().tolist() == [500.0, 610.0, 420.0]

    assert cols["neg"]["n_missing"] == 3
    assert cols["neg"]["declared_missing"] == {
        "values": [],
        "ranges": [["LOWEST", -1]],
    }
    assert cols["neg"]["reserved_code_cells"] == {"-5": 2, "-1": 1}
    assert df["neg"].dropna().tolist() == [10.0, 20.0, 0.0]

    assert cols["code"]["n_missing"] == 3
    assert cols["code"]["declared_missing"] == {"values": ["ZZZ"], "ranges": []}
    assert cols["code"]["reserved_code_cells"] == {"ZZZ": 2}
    assert df["code"].isna().tolist() == [False, True, False, True, False, True]
    assert df["code"].dropna().tolist() == ["a", "b", "c"]


def test_registry_missing_codes_emptied_with_and_without_label(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "regcodes.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "score": [10.0, 95.0, 20.0, 88.0, 30.0, 95.0],
            "code": ["ok", "XX", "ok", "YY", "ok", "XX"],
        },
        value_labels={
            "score": {95: "Withheld by school"},
            "code": {"XX": "Withheld"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "score",
                        "type": "continuous",
                        "codebook": {"missing_codes": [95, 88]},
                    },
                    {
                        "name": "code",
                        "type": "categorical",
                        "codebook": {"missing_codes": ["XX", "YY"]},
                    },
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "code"],
    }
    result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out")

    df = pd.read_csv(result.path)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    cols = manifest["columns"]

    assert df["score"].dropna().tolist() == [10.0, 20.0, 30.0]
    assert cols["score"]["n_missing"] == 3
    assert cols["score"]["own_missing_codes"] == ["88", "95"]
    assert cols["score"]["registry_codes"] == {
        "95": "Withheld by school",
        "88": None,
    }
    assert cols["score"]["reserved_code_cells"] == {"88": 1, "95": 2}

    assert df["code"].dropna().tolist() == ["ok", "ok", "ok"]
    assert cols["code"]["n_missing"] == 3
    assert "own_missing_codes" not in cols["code"]
    assert cols["code"]["registry_codes"] == {"XX": "Withheld", "YY": None}
    assert cols["code"]["reserved_code_cells"] == {"XX": 2, "YY": 1}


@pytest.mark.parametrize(
    ("target_col", "codebook", "expected"),
    [
        (
            "country",
            {"missing_codes": [99]},
            "The registry lists 99 as a missing code of country, whose values in kinds.sav are text.",
        ),
        (
            "country",
            {"missing_codes": [99.0]},
            "The registry lists 99 as a missing code of country, whose values in kinds.sav are text.",
        ),
        (
            "score",
            {"missing_codes": ["99"]},
            "The registry lists '99' as a missing code of score, whose values in kinds.sav are numbers.",
        ),
        (
            "score",
            {"missing_codes": [True]},
            "The registry lists True as a missing code of score: YAML reads "
            "an unquoted yes, no, on or off as true or false, so write that "
            "code in quotes.",
        ),
        (
            "country",
            {"value_codes": [False]},
            "The registry lists False as a value code of country: YAML reads "
            "an unquoted yes, no, on or off as true or false, so write that "
            "code in quotes.",
        ),
        (
            "score",
            {"value_codes": [None]},
            "The registry lists None as a value code of score, which is neither a number nor text.",
        ),
    ],
)
def test_registry_code_wrong_kind_stops(
    tmp_path: Path,
    target_col: str,
    codebook: dict[str, Any],
    expected: str,
) -> None:
    raw = _sav(
        tmp_path / "kinds.sav",
        {
            "passed": [0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0],
            "country": ["USA", "FRA", "DEU", "USA"],
        },
    )
    score_entry: dict[str, Any] = {"name": "score", "type": "continuous"}
    country_entry: dict[str, Any] = {"name": "country", "type": "categorical"}
    if target_col == "score":
        score_entry["codebook"] = codebook
    else:
        country_entry["codebook"] = codebook
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [score_entry, country_entry]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "country"],
    }
    out_dir = tmp_path / "out_never"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == expected
    assert not out_dir.exists()


def test_undeclared_like_missing_counted_on_non_role_column(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "nonrole.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "item": [1.0, 2.0, 97.0, 98.0, 1.0, 97.0],
        },
        value_labels={
            "item": {1: "Yes", 2: "No", 97: "Valid Skip", 98: "No Response"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "item",
                        "type": "categorical",
                        "protected_attribute": True,
                    },
                ],
            },
        },
    )
    spec = {"task_type": "prediction", "outcome_variable": "passed"}
    result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_basic")

    df = pd.read_csv(result.path)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert df["item"].tolist() == [1.0, 2.0, 97.0, 98.0, 1.0, 97.0]
    assert manifest["columns"]["item"]["n_missing"] == 0
    assert manifest["columns"]["item"]["undeclared_like_missing"] == {
        "97": 2,
        "98": 1,
    }

    # Also pin exact per-column manifest key order when every optional key applies.
    raw_full = _sav(
        tmp_path / "allkeys.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1, 0],
            "item": [1.0, 95.0, 96.0, 97.0, 98.0, 99.0, 2.0],
        },
        missing={"item": [98.0, 99.0]},
        value_labels={
            "item": {
                1: "Yes",
                2: "No",
                95: "Other",
                96: "Valid Skip",
                97: "No Response",
                98: "Invalid",
                99: "Missing",
            },
        },
    )
    reg_full = _registry(
        data_file=raw_full.name,
        n_students=7,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "item",
                        "type": "categorical",
                        "protected_attribute": True,
                        "codebook": {"missing_codes": [95], "value_codes": [96]},
                    },
                ],
            },
        },
    )
    res_full = _run(raw_full, spec=spec, reg=reg_full, out_dir=tmp_path / "out_full")
    manifest_full = json.loads(Path(res_full.manifest_path).read_text(encoding="utf-8"))
    item_entry = manifest_full["columns"]["item"]
    assert list(item_entry.keys()) == [
        "dtype",
        "role",
        "n_missing",
        "pct_missing",
        "n_unique",
        "own_missing_codes",
        "declared_missing",
        "registry_codes",
        "value_codes",
        "reserved_code_cells",
        "undeclared_like_missing",
    ]
    assert item_entry["own_missing_codes"] == ["95"]
    assert item_entry["declared_missing"] == {"values": [98, 99], "ranges": []}
    assert item_entry["registry_codes"] == {"95": "Other"}
    assert item_entry["value_codes"] == {"96": "Valid Skip"}
    assert item_entry["reserved_code_cells"] == {"95": 1, "98": 1, "99": 1}
    assert item_entry["undeclared_like_missing"] == {"97": 1}


def test_undeclared_like_missing_stops_on_role_variable(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "role_label.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "item": [1.0, 2.0, 97.0, 98.0, 1.0, 97.0],
        },
        value_labels={
            "item": {1: "Yes", 2: "No", 97: "Valid Skip", 98: "No Response"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "item", "type": "categorical"}]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["item"],
    }
    out_dir = tmp_path / "out_stop"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == (
        "item holds 2 cells at 97 ('Valid Skip'), which role_label.sav does "
        "not declare as missing and the registry does not list. List it in "
        "the registry's missing_codes, or in its value_codes if it is a value."
    )
    assert not out_dir.exists()

    # Single-label check for VALID SKIP alone.
    raw_vs = _sav(
        tmp_path / "valid_skip_only.sav",
        {
            "passed": [0, 1, 0, 1],
            "item": [1.0, 97.0, 2.0, 1.0],
        },
        value_labels={"item": {1: "Yes", 2: "No", 97: "Valid Skip"}},
    )
    reg_vs = _registry(
        data_file=raw_vs.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "item", "type": "categorical"}]},
        },
    )
    out_vs = tmp_path / "out_vs"
    with pytest.raises(se.SpssExtractionStop) as caught_vs:
        _run(raw_vs, spec=spec, reg=reg_vs, out_dir=out_vs)
    assert str(caught_vs.value) == (
        "item holds 1 cells at 97 ('Valid Skip'), which valid_skip_only.sav "
        "does not declare as missing and the registry does not list. List it "
        "in the registry's missing_codes, or in its value_codes if it is a value."
    )
    assert not out_vs.exists()


def test_value_code_allows_like_missing_label_and_keeps_value(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "valcodes.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "item": [1.0, 2.0, 97.0, 98.0, 1.0, 97.0],
        },
        value_labels={
            "item": {1: "Yes", 2: "No", 97: "Valid Skip", 98: "No Response"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "item",
                        "type": "categorical",
                        "codebook": {"value_codes": [97, 98]},
                    },
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["item"],
    }
    result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out")

    df = pd.read_csv(result.path)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert df["item"].tolist() == [1.0, 2.0, 97.0, 98.0, 1.0, 97.0]
    assert manifest["columns"]["item"]["n_missing"] == 0
    assert manifest["columns"]["item"]["value_codes"] == {
        "97": "Valid Skip",
        "98": "No Response",
    }
    assert "undeclared_like_missing" not in manifest["columns"]["item"]


@pytest.mark.parametrize(
    ("target_col", "codebook", "expected"),
    [
        (
            "country",
            {"missing_codes": "NA"},
            "The registry's codebook.missing_codes of country is not a list of codes.",
        ),
        (
            "country",
            {"value_codes": "NA"},
            "The registry's codebook.value_codes of country is not a list of codes.",
        ),
        (
            "score",
            {"missing_codes": 5},
            "The registry's codebook.missing_codes of score is not a list of codes.",
        ),
        (
            "score",
            {"value_codes": None},
            "The registry's codebook.value_codes of score is not a list of codes.",
        ),
        (
            "score",
            {"missing_codes": {99: "Missing"}},
            "The registry's codebook.missing_codes of score is not a list of codes.",
        ),
    ],
)
def test_registry_codebook_not_a_list_stops(
    tmp_path: Path,
    target_col: str,
    codebook: dict[str, Any],
    expected: str,
) -> None:
    raw = _sav(
        tmp_path / "notlist.sav",
        {
            "passed": [0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0],
            "country": ["N", "A", "NA", "OK"],
        },
    )
    score_entry: dict[str, Any] = {"name": "score", "type": "continuous"}
    country_entry: dict[str, Any] = {"name": "country", "type": "categorical"}
    if target_col == "score":
        score_entry["codebook"] = codebook
    else:
        country_entry["codebook"] = codebook
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [score_entry, country_entry]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "country"],
    }
    out_dir = tmp_path / "out_notlist"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == expected
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("target_col", "codebook", "expected"),
    [
        (
            "grade",
            {"missing_codes": [95], "value_codes": [95]},
            "The registry lists 95 as both a missing code and a value code of grade.",
        ),
        (
            "grade",
            {"missing_codes": [6], "value_codes": [6.0]},
            "The registry lists 6 as both a missing code and a value code of grade.",
        ),
        (
            "grade",
            {"missing_codes": [6.0], "value_codes": [6]},
            "The registry lists 6 as both a missing code and a value code of grade.",
        ),
        (
            "country",
            {"missing_codes": ["ZZZ"], "value_codes": ["ZZZ  "]},
            "The registry lists 'ZZZ' as both a missing code and a value code of country.",
        ),
        (
            "country",
            {"missing_codes": ["ZZZ  "], "value_codes": ["ZZZ"]},
            "The registry lists 'ZZZ' as both a missing code and a value code of country.",
        ),
    ],
)
def test_registry_code_in_both_lists_stops(
    tmp_path: Path,
    target_col: str,
    codebook: dict[str, Any],
    expected: str,
) -> None:
    raw = _sav(
        tmp_path / "bothlists.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "grade": [9.0, 10.0, 95.0, 11.0, 12.0, 95.0],
            "country": ["USA", "FRA", "ZZZ", "DEU", "USA", "FRA"],
        },
        value_labels={"grade": {95: "Special program"}},
    )
    grade_entry: dict[str, Any] = {"name": "grade", "type": "ordinal"}
    country_entry: dict[str, Any] = {"name": "country", "type": "categorical"}
    if target_col == "grade":
        grade_entry["codebook"] = codebook
    else:
        country_entry["codebook"] = codebook
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [grade_entry, country_entry]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["grade", "country"],
    }
    out_dir = tmp_path / "out_both"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == expected
    assert not out_dir.exists()


def test_value_code_declared_missing_by_file_stops(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "conflict.sav",
        {
            "passed": [0, 1, 0, 1],
            "item": [1.0, 2.0, 99.0, 1.0],
            "score": [50.0, 9997.0, 60.0, 70.0],
        },
        missing={
            "item": [99.0],
            "score": [{"lo": 9996.0, "hi": 9999.0}],
        },
    )
    reg_discrete = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "item",
                        "type": "categorical",
                        "codebook": {"value_codes": [99]},
                    },
                ],
            },
        },
    )
    out_a = tmp_path / "out_a"
    with pytest.raises(se.SpssExtractionStop) as caught_a:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["item"],
            },
            reg=reg_discrete,
            out_dir=out_a,
        )
    assert str(caught_a.value) == (
        "The registry lists 99 as a value code of item, "
        "but conflict.sav declares it as missing."
    )
    assert not out_a.exists()

    reg_range = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "score",
                        "type": "continuous",
                        "codebook": {"value_codes": [9997]},
                    },
                ],
            },
        },
    )
    out_b = tmp_path / "out_b"
    with pytest.raises(se.SpssExtractionStop) as caught_b:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score"],
            },
            reg=reg_range,
            out_dir=out_b,
        )
    assert str(caught_b.value) == (
        "The registry lists 9997 as a value code of score, "
        "but conflict.sav declares it as missing."
    )
    assert not out_b.exists()


def test_name_check_case_mismatch_stops_with_both_spellings(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "case.sav",
        {
            "passed": [0, 1, 0, 1],
            "SCORE": [10.0, 20.0, 30.0, 40.0],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    out_dir = tmp_path / "out_case"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == "In case.sav, score is spelled SCORE."
    assert not out_dir.exists()


def test_name_check_absent_role_and_subset_variables(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "absent.sav",
        {
            "passed": [0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0],
        },
    )
    base_vars = {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {"background": [{"name": "score", "type": "continuous"}]},
    }

    out_role = tmp_path / "out_role"
    with pytest.raises(se.SpssExtractionStop) as caught_role:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score", "grade"],
            },
            reg=_registry(data_file=raw.name, n_students=4, variables=base_vars),
            out_dir=out_role,
        )
    assert str(caught_role.value) == "grade is not a variable of absent.sav."
    assert not out_role.exists()

    out_sub = tmp_path / "out_sub"
    with pytest.raises(se.SpssExtractionStop) as caught_sub:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score"],
            },
            reg=_registry(
                data_file=raw.name,
                n_students=4,
                variables=base_vars,
                subset={"variable": "country", "value": "USA"},
            ),
            out_dir=out_sub,
        )
    assert str(caught_sub.value) == "country is not a variable of absent.sav."
    assert not out_sub.exists()

    out_wt = tmp_path / "out_wt"
    with pytest.raises(se.SpssExtractionStop) as caught_wt:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score"],
            },
            reg=_registry(
                data_file=raw.name,
                n_students=4,
                variables=base_vars,
                survey_design={
                    "replicate_weights": {"available": False},
                    "weights": {"variables": ["weight"]},
                },
            ),
            out_dir=out_wt,
        )
    assert str(caught_wt.value) == "weight is not a variable of absent.sav."
    assert not out_wt.exists()


def test_derived_treatment_not_checked_as_raw_name_and_built(tmp_path: Path) -> None:
    recipe = {
        "version": 1,
        "kind": "threshold",
        "operator": "gt",
        "value": 50,
        "sentinels": [],
        "output_labels": {"0": "At or below 50", "1": "Above 50"},
        "missing_rule": "NA when source is NA",
    }
    raw = _sav(
        tmp_path / "derived.sav",
        {
            "passed": [0, 1, 1, 0],
            "score": [40.0, 60.0, 75.0, 99.0],
        },
        missing={"score": [99.0]},
    )
    reg = _registry(
        name="gen_derived",
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
        derived_variables={
            "high_score": {
                "type": "binary",
                "source_columns": ["score"],
                "recipe": recipe,
                "codebook": {"variable": "score"},
            },
        },
    )
    spec = {
        "task_type": "causal_soo",
        "outcome_variable": "passed",
        "treatment": {"variable": "high_score"},
        "derived_variables": [
            {
                "name": "high_score",
                "type": "binary",
                "source_columns": ["score"],
                "recipe": recipe,
            },
        ],
    }
    result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_ok")

    assert result.columns == ["passed", "score", "high_score"]
    assert result.derived == ["high_score"]
    df = pd.read_csv(result.path)
    assert df["high_score"].iloc[:3].tolist() == [0.0, 1.0, 1.0]
    assert pd.isna(df["high_score"].iloc[3])

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["columns"]["high_score"]["role"] == "derived"
    assert manifest["spec_variables"]["high_score"] == {
        "role": "treatment",
        "present": True,
    }

    # Source column of the derived variable IS checked against the header.
    raw_missing_src = _sav(
        tmp_path / "nosource.sav",
        {"passed": [0, 1, 1, 0], "grade": [9, 10, 11, 12]},
    )
    out_bad = tmp_path / "out_bad"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw_missing_src, spec=spec, reg=reg, out_dir=out_bad)
    assert str(caught.value) == "score is not a variable of nosource.sav."
    assert not out_bad.exists()


def test_subset_text_and_manifest_record(tmp_path: Path, monkeypatch) -> None:
    raw = _sav(
        tmp_path / "sub_text.sav",
        {
            "country": ["USA ", "FRA", "USA", "DEU", "USA ", "FRA"],
            "passed": [0, 1, 1, 0, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=3,
        subset={"variable": "country", "value": "USA"},
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {"name": "country", "type": "categorical"},
                ],
            },
        },
    )
    spec_drop = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    res = _run(raw, spec=spec_drop, reg=reg, out_dir=tmp_path / "out_drop")
    assert res.n_rows == 3
    assert res.columns == ["passed", "score"]
    df = pd.read_csv(res.path)
    assert df["score"].tolist() == [10.0, 30.0, 50.0]

    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    expected_keys = [
        "dataset",
        "source_path",
        "source_sha256",
        "source_kind",
        "source_columns",
        "n_rows",
        "subset",
        "n_columns",
        "columns",
        "derived_variables",
        "derived",
        "spec_variables",
        "brr",
        "missing_rule_declared",
        "undeclared_like_missing_rule",
        "file_value_labels",
        "file_value_labels_left_out",
        "created",
    ]
    assert list(manifest.keys()) == expected_keys
    assert manifest["subset"] == {
        "variable": "country",
        "value": "USA",
        "rows_in_file": 6,
        "rows_in_subset": 3,
    }

    # Explicitly inject trailing spaces on read to exercise rstrip on live cells.
    real_read_sav = pyreadstat.read_sav

    def padded_read_sav(*args, **kwargs):
        frame, meta = real_read_sav(*args, **kwargs)
        if not kwargs.get("metadataonly") and "country" in frame.columns:
            frame = frame.copy()
            frame["country"] = pd.Series(
                ["USA ", "FRA ", "USA  ", "DEU ", "USA", "FRA"],
                dtype="str",
            )
        return frame, meta

    monkeypatch.setattr(pyreadstat, "read_sav", padded_read_sav)
    spec_keep = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "country"],
    }
    res_keep = _run(raw, spec=spec_keep, reg=reg, out_dir=tmp_path / "out_keep")
    assert res_keep.columns == ["country", "passed", "score"]
    df_keep = pd.read_csv(res_keep.path)
    assert df_keep["country"].tolist() == ["USA", "USA", "USA"]
    assert df_keep["score"].tolist() == [10.0, 30.0, 50.0]


def test_subset_numeric_matches_int_and_string_value(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "sub_num.sav",
        {
            "country_code": [840.0, 250.0, 840.0, 276.0, 840.0, 250.0],
            "passed": [0, 1, 1, 0, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    variables = {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {"background": [{"name": "score", "type": "continuous"}]},
    }

    for tag, sub_value in (("int", 840), ("str", "840")):
        reg = _registry(
            data_file=raw.name,
            n_students=3,
            subset={"variable": "country_code", "value": sub_value},
            variables=variables,
        )
        res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / f"out_{tag}")
        assert res.n_rows == 3
        assert res.columns == ["passed", "score"]
        df = pd.read_csv(res.path)
        assert df["score"].tolist() == [10.0, 30.0, 50.0]
        manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
        assert manifest["subset"] == {
            "variable": "country_code",
            "value": sub_value,
            "rows_in_file": 6,
            "rows_in_subset": 3,
        }


def test_subset_no_row_and_text_against_numeric_stop(tmp_path: Path) -> None:
    raw_text = _sav(
        tmp_path / "sub_text.sav",
        {
            "country": ["USA", "FRA", "USA", "DEU"],
            "passed": [0, 1, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0],
        },
    )
    raw_num = _sav(
        tmp_path / "sub_num.sav",
        {
            "country_code": [840.0, 250.0, 840.0, 276.0],
            "passed": [0, 1, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0],
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    variables = {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {"background": [{"name": "score", "type": "continuous"}]},
    }

    cases = [
        (
            raw_text,
            {"variable": "country", "value": "JPN"},
            "The subset country = JPN holds no row of sub_text.sav.",
        ),
        (
            raw_num,
            {"variable": "country_code", "value": 999},
            "The subset country_code = 999 holds no row of sub_num.sav.",
        ),
        (
            raw_num,
            {"variable": "country_code", "value": "USA"},
            "The subset country_code = USA holds no row of sub_num.sav.",
        ),
    ]
    for index, (raw, subset_cfg, expected) in enumerate(cases):
        reg = _registry(
            data_file=raw.name,
            n_students=2,
            subset=subset_cfg,
            variables=variables,
        )
        out_dir = tmp_path / f"out_empty_{index}"
        with pytest.raises(se.SpssExtractionStop) as caught:
            _run(raw, spec=spec, reg=reg, out_dir=out_dir)
        assert str(caught.value) == expected
        assert not out_dir.exists()


def test_number_rows_none_stops_before_reading_data(
    tmp_path: Path, monkeypatch
) -> None:
    raw = _sav(
        tmp_path / "norows.sav",
        {"passed": [0, 1, 0, 1], "score": [10.0, 20.0, 30.0, 40.0]},
    )
    real_read_sav = pyreadstat.read_sav
    calls: list[dict[str, Any]] = []

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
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

    monkeypatch.setattr(pyreadstat, "read_sav", spy)
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    out_dir = tmp_path / "out_norows"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score"],
            },
            reg=reg,
            out_dir=out_dir,
        )
    assert str(caught.value) == (
        "norows.sav does not say how many rows it holds, so it is not read."
    )
    assert len(calls) == 1
    assert not out_dir.exists()


def test_cell_cap_stops_before_reading_data(tmp_path: Path, monkeypatch) -> None:
    raw = _sav(
        tmp_path / "cap.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "grade": [9.0, 10.0, 9.0, 11.0, 10.0, 12.0],
        },
    )
    real_read_sav = pyreadstat.read_sav
    calls: list[dict[str, Any]] = []

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return real_read_sav(*args, **kwargs)

    monkeypatch.setattr(pyreadstat, "read_sav", spy)
    # 6 rows <= 10 < 18 cells (6 * 3): catches a rows-only cap computation.
    monkeypatch.setattr(se, "CELL_CAP", 10)
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {"name": "grade", "type": "ordinal"},
                ],
            },
        },
    )
    out_dir = tmp_path / "out_cap"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score", "grade"],
            },
            reg=reg,
            out_dir=out_dir,
        )
    assert str(caught.value) == (
        "cap.sav holds 6 rows; reading 3 of its columns is 18 cells, "
        "above this version's limit of 10."
    )
    assert len(calls) == 1
    assert not out_dir.exists()


def test_date_column_stops_from_metadata(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "dates.sav",
        {
            "passed": [0, 1, 0, 1],
            "when": [0.0, 86400.0, 172800.0, 259200.0],
        },
        formats={"when": "DATE11"},
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "when", "type": "continuous"}]},
        },
    )
    out_dir = tmp_path / "out_date"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["when"],
            },
            reg=reg,
            out_dir=out_dir,
        )
    assert str(caught.value) == (
        "when is a date or time in dates.sav (format DATE11); "
        "this version does not extract dates."
    )
    assert not out_dir.exists()


def test_text_treatment_stops_in_causal_but_allowed_in_prediction(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "treat.sav",
        {
            "passed": [0, 1, 0, 1],
            "arm": ["ctrl", "trt", "ctrl", "trt"],
        },
    )
    arm_recipe = {
        "version": 1,
        "kind": "recode",
        "input_values": {"ctrl": 0, "trt": 1},
        "sentinels": [],
        "output_labels": {"0": "Control", "1": "Treated"},
        "missing_rule": "NA when source is NA",
    }
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "arm", "type": "categorical"}]},
        },
        derived_variables={
            "arm_derived": {
                "type": "binary",
                "source_columns": ["arm"],
                "recipe": arm_recipe,
                "codebook": {"variable": "arm"},
            },
        },
    )
    expected = (
        "arm, the treatment, is text in treat.sav; "
        "this version counts a treatment only from numbers."
    )

    causal_specs = [
        {
            "task_type": "causal_soo",
            "outcome_variable": "passed",
            "treatment": {"variable": "arm"},
        },
        {
            "task_type": "causal_itr",
            "outcome_variable": "passed",
            "treatment": "arm",
        },
        {
            "task_type": "causal_soo",
            "outcome_variable": "passed",
            "treatment": {"variable": "arm_derived"},
            "derived_variables": [
                {
                    "name": "arm_derived",
                    "type": "binary",
                    "source_columns": ["arm"],
                    "recipe": arm_recipe,
                },
            ],
        },
    ]
    for index, causal_spec in enumerate(causal_specs):
        out_dir = tmp_path / f"out_causal_{index}"
        with pytest.raises(se.SpssExtractionStop) as caught:
            _run(raw, spec=causal_spec, reg=reg, out_dir=out_dir)
        assert str(caught.value) == expected
        assert not out_dir.exists()

    # Same text column under a prediction spec does not stop.
    pred_result = _run(
        raw,
        spec={
            "task_type": "prediction",
            "outcome_variable": "passed",
            "treatment": {"variable": "arm"},
        },
        reg=reg,
        out_dir=tmp_path / "out_pred",
    )
    assert pred_result.columns == ["arm", "passed"]
    assert pred_result.n_rows == 4


def test_read_sav_spy_arguments_and_read_error(
    tmp_path: Path, monkeypatch
) -> None:
    raw = _sav(
        tmp_path / "spy.sav",
        {
            "country": ["USA", "FRA", "USA", "DEU"],
            "passed": [0, 1, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0],
            "extra": [1, 2, 3, 4],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=2,
        subset={"variable": "country", "value": "USA"},
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }

    real_read_sav = pyreadstat.read_sav
    calls: list[dict[str, Any]] = []

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return real_read_sav(*args, **kwargs)

    monkeypatch.setattr(pyreadstat, "read_sav", spy)
    _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_ok")

    assert len(calls) == 2
    assert calls[0] == {"metadataonly": True, "user_missing": True}
    assert "row_limit" not in calls[0]
    assert calls[1] == {
        "usecols": ["passed", "score", "country"],
        "user_missing": True,
        "disable_datetime_conversion": True,
        "apply_value_formats": False,
    }
    assert "row_limit" not in calls[1]

    # Metadata read failure wrapped with error type.
    def fail_meta(*args, **kwargs):
        raise OSError("cannot open")

    monkeypatch.setattr(pyreadstat, "read_sav", fail_meta)
    out_meta_err = tmp_path / "out_meta_err"
    with pytest.raises(se.SpssExtractionStop) as caught_meta:
        _run(raw, spec=spec, reg=reg, out_dir=out_meta_err)
    assert str(caught_meta.value) == "spy.sav could not be read (OSError)."
    assert not out_meta_err.exists()

    # Data read failure wrapped with error type.
    def fail_data(*args, **kwargs):
        if kwargs.get("metadataonly"):
            return real_read_sav(*args, **kwargs)
        raise RuntimeError("truncated file")

    monkeypatch.setattr(pyreadstat, "read_sav", fail_data)
    out_data_err = tmp_path / "out_data_err"
    with pytest.raises(se.SpssExtractionStop) as caught_data:
        _run(raw, spec=spec, reg=reg, out_dir=out_data_err)
    assert str(caught_data.value) == "spy.sav could not be read (RuntimeError)."
    assert not out_data_err.exists()


def test_no_nces_rule_keeps_minus_nine_and_minus_eight(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "nces.sav",
        {
            "passed": [0, 1, 0, 1],
            "score": [-9.0, -8.0, -7.0, 50.0],
            "group": ["Missing", "Refused", "ok", "Not applicable"],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous", "range": [0, 100]},
                    {"name": "group", "type": "categorical"},
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "group"],
    }
    res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out")

    df = pd.read_csv(res.path)
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert df["score"].tolist() == [-9.0, -8.0, -7.0, 50.0]
    assert df["group"].tolist() == ["Missing", "Refused", "ok", "Not applicable"]
    assert manifest["columns"]["score"]["n_missing"] == 0
    assert manifest["columns"]["group"]["n_missing"] == 0
    assert "reserved_below" not in manifest["columns"]["score"]
    assert "reserved_code_cells" not in manifest["columns"]["score"]


def test_derived_recipe_error_wrapped_as_stop(tmp_path: Path) -> None:
    recipe = {
        "version": 1,
        "kind": "recode",
        "input_values": {"1": 0, "2": 1},
        "sentinels": [],
        "output_labels": {"0": "Low", "1": "High"},
        "missing_rule": "NA when source is NA",
    }
    raw = _sav(
        tmp_path / "bad_recipe.sav",
        {
            "passed": [0, 1, 0, 1],
            "grade": [1.0, 2.0, 3.0, 1.0],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "grade", "type": "ordinal"}]},
        },
        derived_variables={
            "high_grade": {
                "type": "binary",
                "source_columns": ["grade"],
                "recipe": recipe,
                "codebook": {"variable": "grade"},
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["high_grade"],
        "derived_variables": [
            {
                "name": "high_grade",
                "type": "binary",
                "source_columns": ["grade"],
                "recipe": recipe,
            },
        ],
    }
    out_dir = tmp_path / "out_recipe_err"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    message = str(caught.value)
    assert message.startswith(
        "The derived variable high_grade could not be built from "
        "bad_recipe.sav: RecipeError: "
    )
    assert message.endswith(".")
    assert not out_dir.exists()


def test_sample_size_mismatch_stops_without_writing(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "rows.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
    )
    variables = {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {"background": [{"name": "score", "type": "continuous"}]},
    }
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    out_bad = tmp_path / "out_bad"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(
            raw,
            spec=spec,
            reg=_registry(data_file=raw.name, n_students=10, variables=variables),
            out_dir=out_bad,
        )
    assert str(caught.value) == (
        "The extract holds 6 rows, and the registry's levels.student is 10."
    )
    assert not out_bad.exists()

    res_ok = _run(
        raw,
        spec=spec,
        reg=_registry(data_file=raw.name, n_students=6, variables=variables),
        out_dir=tmp_path / "out_ok",
    )
    assert res_ok.n_rows == 6


def test_nothing_written_before_stops(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "stops.sav",
        {
            "passed": [0, 1, 0, 1],
            "SCORE": [10.0, 20.0, 30.0, 40.0],
            "item": [1.0, 97.0, 2.0, 1.0],
            "grade": [1.0, 2.0, 3.0, 1.0],
        },
        value_labels={"item": {1: "Yes", 2: "No", 97: "Omitted"}},
    )
    bad_recipe = {
        "version": 1,
        "kind": "recode",
        "input_values": {"1": 0, "2": 1},
        "sentinels": [],
        "output_labels": {"0": "Low", "1": "High"},
        "missing_rule": "NA when source is NA",
    }
    base_vars = {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {
            "background": [
                {"name": "SCORE", "type": "continuous"},
                {"name": "item", "type": "categorical"},
                {"name": "grade", "type": "ordinal"},
            ],
        },
    }

    stop_cases = [
        (
            "case_mismatch",
            {"task_type": "prediction", "outcome_variable": "passed", "predictor_set": ["score"]},
            _registry(data_file=raw.name, n_students=4, variables=base_vars),
            "In stops.sav, score is spelled SCORE.",
        ),
        (
            "undeclared_role_label",
            {"task_type": "prediction", "outcome_variable": "passed", "predictor_set": ["item"]},
            _registry(data_file=raw.name, n_students=4, variables=base_vars),
            "item holds 1 cells at 97 ('Omitted'), which stops.sav does not "
            "declare as missing and the registry does not list.",
        ),
        (
            "derived_recipe_error",
            {
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["high_grade"],
                "derived_variables": [
                    {
                        "name": "high_grade",
                        "type": "binary",
                        "source_columns": ["grade"],
                        "recipe": bad_recipe,
                    },
                ],
            },
            _registry(
                data_file=raw.name,
                n_students=4,
                variables=base_vars,
                derived_variables={
                    "high_grade": {
                        "type": "binary",
                        "source_columns": ["grade"],
                        "recipe": bad_recipe,
                        "codebook": {"variable": "grade"},
                    },
                },
            ),
            "The derived variable high_grade could not be built from "
            "stops.sav: RecipeError: ",
        ),
        (
            "sample_size_mismatch",
            {"task_type": "prediction", "outcome_variable": "passed", "predictor_set": ["SCORE"]},
            _registry(data_file=raw.name, n_students=9, variables=base_vars),
            "The extract holds 4 rows, and the registry's levels.student is 9.",
        ),
    ]
    for label, spec, reg, expected_words in stop_cases:
        out_dir = tmp_path / f"never_{label}"
        with pytest.raises(se.SpssExtractionStop) as caught:
            _run(raw, spec=spec, reg=reg, out_dir=out_dir)
        assert expected_words in str(caught.value)
        assert not out_dir.exists(), f"{label} created output_dir before stopping"


def test_treatment_facts_present_for_causal_spec(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "causal.sav",
        {
            "score": [55.0, 62.0, 48.0, 71.0, 65.0, 59.0],
            "treated": [0.0, 1.0, 0.0, 1.0, 99.0, 1.0],
            "grade": [9.0, 10.0, 9.0, 11.0, 10.0, 12.0],
        },
        missing={"treated": [99.0]},
        value_labels={"treated": {0: "No", 1: "Yes", 99: "Missing"}},
    )
    reg = _registry(
        name="gen_causal",
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "score", "type": "continuous", "range": [0, 100]}],
            "treatments": [{"name": "treated", "type": "binary"}],
            "predictors": {"background": [{"name": "grade", "type": "ordinal"}]},
        },
    )
    spec = {
        "task_type": "causal_soo",
        "outcome_variable": "score",
        "treatment": {"variable": "treated"},
        "adjustment_set": ["grade"],
    }
    res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_causal")
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))

    assert "treatment_facts" in manifest
    assert isinstance(manifest["treatment_facts"], dict)
    assert manifest["treatment_facts"]["schema"] == "treatment-facts/1"
    assert list(manifest.keys())[-1] == "treatment_facts"


def test_catch_all_wraps_unexpected_error(tmp_path: Path, monkeypatch) -> None:
    raw = _sav(
        tmp_path / "boom.sav",
        {"passed": [0, 1, 0, 1], "score": [10.0, 20.0, 30.0, 40.0]},
    )

    def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(se, "collect_variables", explode)
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    out_dir = tmp_path / "out_boom"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec=spec, reg=reg, out_dir=out_dir)
    assert str(caught.value) == "boom.sav could not be extracted (RuntimeError: boom)."
    assert not out_dir.exists()


def test_role_variable_registry_missing_code_with_like_missing_label(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "sm2.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "score": [10.0, 99.0, 20.0, 99.0, 30.0, 40.0],
        },
        value_labels={"score": {99: "No Response"}},
    )
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "score",
                        "type": "continuous",
                        "codebook": {"missing_codes": [99]},
                    },
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score"],
    }
    res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_sm2")
    df = pd.read_csv(res.path)
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))

    assert df["score"].isna().tolist() == [False, True, False, True, False, False]
    assert df["score"].dropna().tolist() == [10.0, 20.0, 30.0, 40.0]
    assert manifest["columns"]["score"]["n_missing"] == 2
    assert manifest["columns"]["score"]["registry_codes"] == {"99": "No Response"}
    assert manifest["columns"]["score"]["reserved_code_cells"] == {"99": 2}
    assert "undeclared_like_missing" not in manifest["columns"]["score"]


def test_text_branch_undeclared_label_value_codes_and_declared_conflict(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "text_rules.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "region": ["N", "S", "NR", "VS", "NR", "ZZZ"],
        },
        missing={"region": ["ZZZ"]},
        value_labels={
            "region": {
                "N": "North",
                "S": "South",
                "NR": "No Response",
                "VS": "Valid Skip",
                "ZZZ": "Missing",
            },
        },
    )

    # 1. Non-role column: text value_codes kept and recorded; undeclared NR counted.
    reg_nonrole = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "region",
                        "type": "categorical",
                        "protected_attribute": True,
                        "codebook": {"value_codes": ["VS"]},
                    },
                ],
            },
        },
    )
    res_nonrole = _run(
        raw,
        spec={"task_type": "prediction", "outcome_variable": "passed"},
        reg=reg_nonrole,
        out_dir=tmp_path / "out_nonrole",
    )
    df = pd.read_csv(res_nonrole.path)
    manifest = json.loads(Path(res_nonrole.manifest_path).read_text(encoding="utf-8"))
    assert df["region"].dropna().tolist() == ["N", "S", "NR", "VS", "NR"]
    assert df["region"].isna().tolist() == [False, False, False, False, False, True]
    assert manifest["columns"]["region"]["n_missing"] == 1
    assert manifest["columns"]["region"]["value_codes"] == {"VS": "Valid Skip"}
    assert manifest["columns"]["region"]["reserved_code_cells"] == {"ZZZ": 1}
    assert manifest["columns"]["region"]["undeclared_like_missing"] == {"NR": 2}

    # 2. Role column: undeclared like-missing text code NR stops the run.
    reg_role = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "region",
                        "type": "categorical",
                        "codebook": {"value_codes": ["VS"]},
                    },
                ],
            },
        },
    )
    spec_role = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["region"],
    }
    out_role = tmp_path / "out_role"
    with pytest.raises(se.SpssExtractionStop) as caught_role:
        _run(raw, spec=spec_role, reg=reg_role, out_dir=out_role)
    assert str(caught_role.value) == (
        "region holds 2 cells at 'NR' ('No Response'), which text_rules.sav "
        "does not declare as missing and the registry does not list. List it "
        "in the registry's missing_codes, or in its value_codes if it is a value."
    )
    assert not out_role.exists()

    # 3. Text value_codes code declared missing by the file stops at step 7.3.
    reg_conflict = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "region",
                        "type": "categorical",
                        "codebook": {"value_codes": ["ZZZ"]},
                    },
                ],
            },
        },
    )
    out_conflict = tmp_path / "out_conflict"
    with pytest.raises(se.SpssExtractionStop) as caught_conflict:
        _run(raw, spec=spec_role, reg=reg_conflict, out_dir=out_conflict)
    assert str(caught_conflict.value) == (
        "The registry lists 'ZZZ' as a value code of region, "
        "but text_rules.sav declares it as missing."
    )
    assert not out_conflict.exists()


def test_blank_text_labelled_like_missing_does_not_stop_or_count(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "blank_label.sav",
        {
            "passed": [0, 1, 0, 1],
            "code": ["ok", " ", "ok", " "],
            "note": ["hi", " ", "hi", " "],
        },
        value_labels={
            "code": {" ": "No response"},
            "note": {" ": "No response"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "code", "type": "categorical"},
                    {
                        "name": "note",
                        "type": "categorical",
                        "protected_attribute": True,
                    },
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["code"],
    }
    res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_blank")
    df = pd.read_csv(res.path)
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))

    assert df["code"].isna().tolist() == [False, True, False, True]
    assert df["code"].dropna().tolist() == ["ok", "ok"]
    assert manifest["columns"]["code"]["n_missing"] == 2
    assert "undeclared_like_missing" not in manifest["columns"]["code"]
    assert manifest["columns"]["note"]["n_missing"] == 2
    assert "undeclared_like_missing" not in manifest["columns"]["note"]


def test_subset_masks_and_counts_kept_rows_only(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "sub_only.sav",
        {
            "country": ["USA", "FRA", "USA", "DEU", "USA", "FRA"],
            "passed": [0, 1, 1, 0, 1, 0],
            "score": [50.0, 999.0, 60.0, 999.0, 70.0, 80.0],
            "item": [1.0, 99.0, 2.0, 99.0, 1.0, 2.0],
            "aux": [1.0, 98.0, 2.0, 98.0, 1.0, 2.0],
        },
        missing={"score": [999.0]},
        value_labels={
            "item": {1: "Yes", 2: "No", 99: "No Response"},
            "aux": {1: "A", 2: "B", 98: "Valid Skip"},
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=3,
        subset={"variable": "country", "value": "USA"},
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {"name": "item", "type": "categorical"},
                    {
                        "name": "aux",
                        "type": "categorical",
                        "protected_attribute": True,
                    },
                ],
            },
        },
    )
    spec = {
        "task_type": "prediction",
        "outcome_variable": "passed",
        "predictor_set": ["score", "item"],
    }
    res = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_sub_only")
    df = pd.read_csv(res.path)
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))

    assert res.n_rows == 3
    assert df["score"].tolist() == [50.0, 60.0, 70.0]
    assert df["item"].tolist() == [1.0, 2.0, 1.0]
    assert manifest["columns"]["score"]["n_missing"] == 0
    assert "reserved_code_cells" not in manifest["columns"]["score"]
    assert all(
        "undeclared_like_missing" not in col
        for col in manifest["columns"].values()
    )


def test_all_eight_like_missing_phrases_counted_including_lower_case(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "phrases.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "item": [1.0, 2.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 98.0],
        },
        value_labels={
            "item": {
                1: "Yes",
                2: "Neutral",
                91: "Missing",
                92: "Invalid entry",
                93: "Omitted item",
                94: "not applicable",
                95: "Not Reached",
                96: "Valid Skip",
                97: "No Response",
                98: "Not Administered",
            },
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=10,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {
                        "name": "item",
                        "type": "categorical",
                        "protected_attribute": True,
                    },
                ],
            },
        },
    )
    res = _run(
        raw,
        spec={"task_type": "prediction", "outcome_variable": "passed"},
        reg=reg,
        out_dir=tmp_path / "out_phrases",
    )
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert manifest["columns"]["item"]["n_missing"] == 0
    assert manifest["columns"]["item"]["undeclared_like_missing"] == {
        "91": 1,
        "92": 1,
        "93": 1,
        "94": 1,
        "95": 1,
        "96": 1,
        "97": 1,
        "98": 1,
    }


def test_wkday_and_month_formats_read_as_numbers_without_stop(
    tmp_path: Path,
) -> None:
    raw = _sav(
        tmp_path / "wkday_month.sav",
        {
            "passed": [0, 1, 0, 1],
            "weekday": [1.0, 2.0, 3.0, 4.0],
            "birth_month": [1.0, 6.0, 9.0, 12.0],
        },
        formats={"weekday": "WKDAY3", "birth_month": "MONTH3"},
    )
    _, meta = pyreadstat.read_sav(str(raw), metadataonly=True, user_missing=True)
    assert meta.original_variable_types["weekday"].upper().startswith("WKDAY")
    assert meta.original_variable_types["birth_month"].upper().startswith("MONTH")

    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "weekday", "type": "ordinal"},
                    {"name": "birth_month", "type": "ordinal"},
                ],
            },
        },
    )
    res = _run(
        raw,
        spec={
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["weekday", "birth_month"],
        },
        reg=reg,
        out_dir=tmp_path / "out_wkday_month",
    )
    df = pd.read_csv(res.path)
    assert df["weekday"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert df["birth_month"].tolist() == [1.0, 6.0, 9.0, 12.0]


def test_cell_cap_exact_equality_passes(tmp_path: Path, monkeypatch) -> None:
    raw = _sav(
        tmp_path / "cap_exact.sav",
        {
            "passed": [0, 1, 0, 1, 0, 1],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "grade": [9.0, 10.0, 9.0, 11.0, 10.0, 12.0],
        },
    )
    monkeypatch.setattr(se, "CELL_CAP", 18)
    reg = _registry(
        data_file=raw.name,
        n_students=6,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {"name": "grade", "type": "ordinal"},
                ],
            },
        },
    )
    res = _run(
        raw,
        spec={
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["score", "grade"],
        },
        reg=reg,
        out_dir=tmp_path / "out_cap_exact",
    )
    assert res.n_rows == 6
    assert res.n_columns == 3
    assert Path(res.path).is_file()
    assert Path(res.manifest_path).is_file()


def test_absent_protected_attribute_stops(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "no_prot.sav",
        {"passed": [0, 1, 0, 1], "score": [10.0, 20.0, 30.0, 40.0]},
    )
    reg = _registry(
        data_file=raw.name,
        n_students=4,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous"},
                    {
                        "name": "subgroup",
                        "type": "categorical",
                        "protected_attribute": True,
                    },
                ],
            },
        },
    )
    out_dir = tmp_path / "out_no_prot"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(
            raw,
            spec={
                "task_type": "prediction",
                "outcome_variable": "passed",
                "predictor_set": ["score"],
            },
            reg=reg,
            out_dir=out_dir,
        )
    assert str(caught.value) == "subgroup is not a variable of no_prot.sav."
    assert not out_dir.exists()


def test_subset_number_matches_text_column(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "sub_num_text.sav",
        {
            "country": ["840", "250", "840", "276"],
            "passed": [0, 1, 1, 0],
            "score": [10.0, 20.0, 30.0, 40.0],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=2,
        subset={"variable": "country", "value": 840},
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    res = _run(
        raw,
        spec={
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["score"],
        },
        reg=reg,
        out_dir=tmp_path / "out_num_text",
    )
    assert res.n_rows == 2
    assert res.columns == ["passed", "score"]
    df = pd.read_csv(res.path)
    assert df["score"].tolist() == [10.0, 30.0]
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert manifest["subset"] == {
        "variable": "country",
        "value": 840,
        "rows_in_file": 4,
        "rows_in_subset": 2,
    }


def test_no_raw_column_named_stops(tmp_path: Path) -> None:
    raw = _sav(
        tmp_path / "no_cols.sav",
        {
            "alpha": [1.0, 2.0],
            "beta": [3.0, 4.0],
            "gamma": [5.0, 6.0],
        },
    )
    reg = _registry(
        data_file=raw.name,
        n_students=2,
        variables={
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {"background": [{"name": "score", "type": "continuous"}]},
        },
    )
    out_dir = tmp_path / "out_no_cols"
    with pytest.raises(se.SpssExtractionStop) as caught:
        _run(raw, spec={"task_type": "prediction"}, reg=reg, out_dir=out_dir)
    assert str(caught.value) == (
        "no raw column named by the research spec or registry exists in "
        "no_cols.sav; header has 3 columns"
    )
    assert not out_dir.exists()
