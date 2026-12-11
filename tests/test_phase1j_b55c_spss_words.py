"""Batch 55c: SPSS words for Data Engineer, treatment reasons, manifest rules, and step (a).

Tests:
- ``DataEngineer._emptied_codes_sentence`` for SPSS (sav/zsav), CSV, and unreadable manifests.
- ``extract_spss_input`` passing the treatment source column's own value labels to
  ``treatment_facts.compute`` without merging labels across columns.
- Exact wording of ``missing_rule_declared`` and ``undeclared_like_missing_rule`` in
  a written SPSS manifest.
- ``registry_resolver.check_value_codes`` refusing ``True`` and ``False`` with the YAML
  quoting guidance while preserving item-order checking and other error wording.

Synthetic SPSS files in ``tmp_path`` and stand-in objects only. No model call, no network,
no write outside ``tmp_path``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyreadstat
import pytest

from src import registry_resolver as rr
from src import spss_extraction as se
from src.agents.data_engineer import DataEngineer
from src.dataset_adapter import GeneratedDatasetAdapter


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


CSV_RULE = (
    "in a continuous variable, -8 and -9; in a continuous variable that "
    "has a range in the registry, every whole negative number below "
    "that range; and the codes a variable's own registry entry lists."
)
CSV_TAIL = (
    " In a continuous variable that has no range in the registry, a "
    "reserved code other than -8 and -9 is still a number in the file. "
    "In a categorical or binary variable the missing-value labels "
    "(text) are empty cells too and are not listed here; where such a "
    "variable is stored as numbers, a reserved code may still be a "
    "number in the file: read the variable's codes in the registry."
)
SPSS_RULE = (
    "in every variable, the values and the ranges the data file itself "
    "declares as missing, the codes a variable's own registry entry lists, "
    "and in a text variable a blank value."
)
SPSS_TAIL = (
    " A value the file does not declare as missing and the registry does "
    "not list is a value."
)
EXPECTED_MISSING_RULE_DECLARED = (
    "In every variable, the values and the ranges the data file declares as "
    "missing, and the codes the variable's own registry entry lists, were "
    "read as no value; so was a blank value in a text variable."
)
EXPECTED_UNDECLARED_LIKE_MISSING_RULE = (
    "A code the data file labels like missing (a label that holds MISSING, "
    "INVALID, OMITTED, NOT APPLICABLE, NOT REACHED, VALID SKIP, NO RESPONSE "
    "or NOT ADMINISTERED, in any case), but does not declare as missing, and "
    "that the variable's own registry entry does not list, stayed a value and "
    "is counted by column under undeclared_like_missing; in a role variable, "
    "or in a source of a derived role variable, it stopped the run. A label "
    "outside these words is not seen, and a real value whose label holds one "
    "of them is counted as one. A blank text value is never counted here: "
    "it is no value, whatever its label."
)


def _stand_in_de(
    folder: Path,
    manifest: Any | None = None,
    *,
    raw_text: str | None = None,
) -> DataEngineer:
    folder.mkdir(parents=True, exist_ok=True)
    if raw_text is not None:
        (folder / "data_manifest.json").write_text(raw_text, encoding="utf-8")
    elif manifest is not None:
        (folder / "data_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(folder))
    return de


def _sav(
    path: Path,
    columns: dict[str, list[Any]],
    *,
    value_labels: dict[str, dict[Any, str]] | None = None,
    missing: dict[str, list[Any]] | None = None,
    compress: bool = False,
) -> Path:
    pyreadstat.write_sav(
        pd.DataFrame(columns),
        str(path),
        variable_value_labels=value_labels or None,
        missing_ranges=missing or None,
        compress=compress,
    )
    return path


def _registry(
    *,
    name: str = "gen_words",
    data_file: str = "sample.sav",
    n_students: int = 6,
    variables: dict[str, Any] | None = None,
    derived_variables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "data_file": data_file,
        "levels": {"student": n_students},
        "survey_design": {"replicate_weights": {"available": False}},
        "variables": variables
        if variables is not None
        else {
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous", "range": [0, 100]},
                ],
            },
        },
    }
    if derived_variables is not None:
        reg["derived_variables"] = derived_variables
    return reg


def _run(
    raw: Path,
    *,
    kind: str = "sav",
    spec: dict[str, Any],
    reg: dict[str, Any],
    out_dir: Path,
):
    return se.extract_spss_input(
        dataset_name=reg["name"],
        raw_path=str(raw),
        kind=kind,
        spec=copy.deepcopy(spec),
        registry=copy.deepcopy(reg),
        output_dir=str(out_dir),
        adapter=GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32),
        run_registry=None,
    )


class TestDataEngineerEmptiedCodesSentence:
    @pytest.mark.parametrize("kind", ["sav", "zsav"])
    def test_spss_manifest_nothing_emptied(self, tmp_path: Path, kind: str) -> None:
        manifest = {
            "source_kind": kind,
            "columns": {
                "score": {"n_missing": 0},
                "group": {"n_missing": 1, "reserved_code_cells": {}},
            },
        }
        de = _stand_in_de(tmp_path / f"empty_{kind}", manifest)
        expected = (
            SPSS_RULE
            + " In this file no variable held a declared or listed code."
            + SPSS_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    def test_spss_manifest_emptied_in_two_columns(self, tmp_path: Path) -> None:
        manifest = {
            "source_kind": "sav",
            "columns": {
                "score": {"reserved_code_cells": {"99": 3, "-9": 1}},
                "grade": {"reserved_code_cells": {"8": 2}},
                "passed": {"n_missing": 0},
            },
        }
        de = _stand_in_de(tmp_path / "two_cols", manifest)
        expected = (
            SPSS_RULE
            + " In this file, by column (codes): grade (8); score (-9, 99)."
            + SPSS_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    def test_spss_manifest_with_undeclared_codes(self, tmp_path: Path) -> None:
        manifest = {
            "source_kind": "zsav",
            "columns": {
                "score": {"reserved_code_cells": {"99": 2}},
                "notes": {"undeclared_like_missing": {"ZZ": 4, "NA": 1}},
                "grade": {"undeclared_like_missing": {"77": 3}},
                "clean": {"undeclared_like_missing": {}},
            },
        }
        de = _stand_in_de(tmp_path / "undeclared", manifest)
        expected = (
            SPSS_RULE
            + " In this file, by column (codes): score (99)."
            + " In this file, codes the file labels like missing but does not "
            "declare, and the registry does not list, are still values, by "
            "column (codes): grade (77); notes (NA, ZZ)."
            + SPSS_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    def test_spss_manifest_nothing_emptied_with_undeclared_codes(
        self, tmp_path: Path
    ) -> None:
        manifest = {
            "source_kind": "sav",
            "columns": {
                "grade": {"undeclared_like_missing": {"77": 2}},
            },
        }
        de = _stand_in_de(tmp_path / "undeclared_only", manifest)
        expected = (
            SPSS_RULE
            + " In this file no variable held a declared or listed code."
            + " In this file, codes the file labels like missing but does not "
            "declare, and the registry does not list, are still values, by "
            "column (codes): grade (77)."
            + SPSS_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    def test_spss_manifest_cuts_both_lists_at_40(self, tmp_path: Path) -> None:
        columns = {
            f"col_{idx:02d}": {
                "reserved_code_cells": {"99": 1},
                "undeclared_like_missing": {"88": 2},
            }
            for idx in range(41)
        }
        manifest = {"source_kind": "sav", "columns": columns}
        de = _stand_in_de(tmp_path / "forty_one", manifest)

        first_40_emptied = "; ".join(f"col_{idx:02d} (99)" for idx in range(40))
        first_40_undeclared = "; ".join(f"col_{idx:02d} (88)" for idx in range(40))
        expected = (
            SPSS_RULE
            + " In this file, by column (codes): "
            + first_40_emptied
            + "; and 1 more columns, listed in data_manifest.json under "
            "reserved_code_cells."
            + " In this file, codes the file labels like missing but does not "
            "declare, and the registry does not list, are still values, by "
            "column (codes): "
            + first_40_undeclared
            + "; and 1 more columns, listed in data_manifest.json under "
            "undeclared_like_missing."
            + SPSS_TAIL
        )
        sentence = de._emptied_codes_sentence()
        assert sentence == expected
        assert "col_40" not in sentence

    @pytest.mark.parametrize(
        "kind_fields",
        [
            {},
            {"source_kind": "csv"},
        ],
    )
    def test_csv_manifest_sentence_unchanged(
        self, tmp_path: Path, kind_fields: dict[str, Any]
    ) -> None:
        manifest = {
            **kind_fields,
            "columns": {
                "score": {"reserved_code_cells": {"-9": 5, "-8": 2}},
                "grade": {"reserved_code_cells": {"-7": 1}},
                "notes": {"undeclared_like_missing": {"99": 4}},
            },
        }
        de = _stand_in_de(
            tmp_path / f"csv_{kind_fields.get('source_kind', 'none')}",
            manifest,
        )
        expected = (
            CSV_RULE
            + " In this file, by column (codes): grade (-7); score (-8, -9)."
            + CSV_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    @pytest.mark.parametrize(
        "kind_fields",
        [
            {},
            {"source_kind": "csv"},
        ],
    )
    def test_csv_manifest_nothing_emptied_unchanged(
        self, tmp_path: Path, kind_fields: dict[str, Any]
    ) -> None:
        manifest = {
            **kind_fields,
            "columns": {"score": {"n_missing": 0}},
        }
        de = _stand_in_de(
            tmp_path / f"csv_empty_{kind_fields.get('source_kind', 'none')}",
            manifest,
        )
        expected = (
            CSV_RULE
            + " In this file no continuous variable held such a code."
            + CSV_TAIL
        )
        assert de._emptied_codes_sentence() == expected

    def test_unreadable_or_no_columns_manifest_unchanged(self, tmp_path: Path) -> None:
        expected = (
            CSV_RULE
            + " (The manifest of this file could not be read, so the columns "
            "it did this in are not listed here.)"
            + CSV_TAIL
        )
        de_missing = _stand_in_de(tmp_path / "missing_manifest")
        assert de_missing._emptied_codes_sentence() == expected

        de_bad_json = _stand_in_de(tmp_path / "bad_json", raw_text="{not valid json")
        assert de_bad_json._emptied_codes_sentence() == expected

        de_no_columns = _stand_in_de(
            tmp_path / "spss_no_columns",
            {"source_kind": "sav"},
        )
        assert de_no_columns._emptied_codes_sentence() == expected


class TestSpssTreatmentReasonLabels:
    def test_raw_treatment_reason_labels(self, tmp_path: Path) -> None:
        raw = _sav(
            tmp_path / "raw_treat.sav",
            {
                "score": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0],
                "treated": [0.0, 1.0, 0.0, 1.0, -9.0, 99.0],
                "grade": [9.0, 10.0, 11.0, 12.0, 9.0, 10.0],
            },
            missing={"treated": [-9.0, 99.0]},
            value_labels={
                "treated": {
                    0: "Control",
                    1: "Assigned",
                    -9: "Not in wave",
                    99: "Declined item",
                },
            },
        )
        reg = _registry(
            name="gen_raw_treat",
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
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_raw")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        assert facts["countable"] is True
        assert facts["source_column"] == "treated"
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "-9", "n": 1, "label": "Not in wave"},
            {"code": "99", "n": 1, "label": "Declined item"},
        ]

    def test_derived_treatment_reason_labels(self, tmp_path: Path) -> None:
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
            tmp_path / "derived_treat.sav",
            {
                "passed": [0, 1, 1, 0, 1, 0],
                "score": [40.0, 60.0, 75.0, 45.0, -9.0, 99.0],
            },
            missing={"score": [-9.0, 99.0]},
            value_labels={
                "score": {
                    -9: "Score not collected",
                    99: "Score withheld",
                },
            },
        )
        reg = _registry(
            name="gen_derived_treat",
            data_file=raw.name,
            n_students=6,
            variables={
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {
                    "background": [
                        {"name": "score", "type": "continuous", "range": [0, 100]},
                    ],
                },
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
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_derived")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        assert facts["countable"] is True
        assert facts["derived"] is True
        assert facts["source_column"] == "score"
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "-9", "n": 1, "label": "Score not collected"},
            {"code": "99", "n": 1, "label": "Score withheld"},
        ]

    def test_other_column_labels_not_used(self, tmp_path: Path) -> None:
        raw = _sav(
            tmp_path / "other_col.sav",
            {
                "score": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0],
                "alpha": [1.0, 2.0, 1.0, 2.0, 98.0, 99.0],
                "treated": [0.0, 1.0, 0.0, 1.0, 98.0, 99.0],
                "zebra": [1.0, 2.0, 1.0, 2.0, 98.0, 99.0],
            },
            missing={
                "alpha": [98.0, 99.0],
                "treated": [98.0, 99.0],
                "zebra": [98.0, 99.0],
            },
            value_labels={
                "alpha": {98: "Alpha ninety eight", 99: "Alpha ninety nine"},
                "treated": {0: "No", 1: "Yes", 99: "Treated ninety nine"},
                "zebra": {98: "Zebra ninety eight", 99: "Zebra ninety nine"},
            },
        )
        reg = _registry(
            name="gen_other_col",
            data_file=raw.name,
            n_students=6,
            variables={
                "outcomes": [{"name": "score", "type": "continuous", "range": [0, 100]}],
                "treatments": [{"name": "treated", "type": "binary"}],
                "predictors": {
                    "background": [
                        {"name": "alpha", "type": "ordinal"},
                        {"name": "zebra", "type": "ordinal"},
                    ],
                },
            },
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "score",
            "treatment": {"variable": "treated"},
            "adjustment_set": ["alpha", "zebra"],
        }
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_other")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        assert facts["countable"] is True
        assert facts["source_column"] == "treated"
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "98", "n": 1, "label": None},
            {"code": "99", "n": 1, "label": "Treated ninety nine"},
        ]

    def test_treatment_value_labels_helper_edges(self) -> None:
        labels_map = {
            "treated": {
                99.0: "Refused",
                1.5: "Half",
                "99": "Text code ignored",
                "NA": "Text ignored",
                True: "Bool ignored",
            },
            "other": {99.0: "Other word"},
        }
        assert se._treatment_value_labels(
            {"treatment": "treated"}, {}, labels_map
        ) == {"99": "Refused", "1.5": "Half"}
        assert se._treatment_value_labels({}, {}, labels_map) == {}
        assert se._treatment_value_labels(
            {"treatment": {"variable": "combo"}},
            {"combo": {"source_columns": ["treated", "other"]}},
            labels_map,
        ) == {}


class TestSpssManifestRuleWords:
    @pytest.mark.parametrize(("kind", "compress"), [("sav", False), ("zsav", True)])
    def test_manifest_holds_exact_new_rule_words(
        self, tmp_path: Path, kind: str, compress: bool
    ) -> None:
        raw = _sav(
            tmp_path / f"rules.{kind}",
            {
                "passed": [0, 1, 1, 0, 1, 0],
                "score": [50.0, 62.5, 75.0, 41.0, 88.0, 12.0],
            },
            compress=compress,
        )
        reg = _registry(name=f"gen_rules_{kind}", data_file=raw.name, n_students=6)
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["score"],
        }
        result = _run(
            raw, kind=kind, spec=spec, reg=reg, out_dir=tmp_path / f"out_{kind}"
        )
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))

        assert manifest["missing_rule_declared"] == EXPECTED_MISSING_RULE_DECLARED
        assert (
            manifest["undeclared_like_missing_rule"]
            == EXPECTED_UNDECLARED_LIKE_MISSING_RULE
        )


class TestStepAValueCodesBoolWords:
    def _registry_with_value_codes(self, value_codes: Any) -> dict[str, Any]:
        return {
            "variables": {
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {
                    "background": [
                        {
                            "name": "score",
                            "type": "continuous",
                            "codebook": {"value_codes": value_codes},
                        },
                    ],
                },
            }
        }

    @pytest.mark.parametrize(
        ("bad_codes", "word"),
        [
            ([True], "True"),
            ([False], "False"),
            ([6, True], "True"),
            (["OK", False], "False"),
            ([True, None], "True"),
        ],
    )
    def test_bool_value_codes_refused_with_yaml_words(
        self, bad_codes: list[Any], word: str
    ) -> None:
        reg = self._registry_with_value_codes(bad_codes)
        expected_core = (
            "The run registry 'reg.yaml': codebook.value_codes of score holds "
            f"{word}: YAML reads an unquoted yes, no, on or off as true or "
            "false, so write that code in quotes."
        )
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.check_value_codes(reg, "'reg.yaml'")
        assert str(caught.value) == str(rr.RunRegistryError(expected_core))
        assert expected_core in str(caught.value)

    @pytest.mark.parametrize("bad_codes", [True, False, [None, True], [float("nan")]])
    def test_non_list_or_earlier_non_bool_keeps_existing_words(
        self, bad_codes: Any
    ) -> None:
        reg = self._registry_with_value_codes(bad_codes)
        expected_core = (
            "The run registry 'reg.yaml': codebook.value_codes of score "
            "must be a list of numbers or strings."
        )
        with pytest.raises(rr.RunRegistryError) as caught:
            rr.check_value_codes(reg, "'reg.yaml'")
        assert str(caught.value) == str(rr.RunRegistryError(expected_core))
        assert expected_core in str(caught.value)
