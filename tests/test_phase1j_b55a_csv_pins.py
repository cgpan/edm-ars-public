"""Batch 55a: sha256 pins for one synthetic CSV extract and two stand-in Data Engineer messages.

What these pins cover:

* **Pin (c):** one synthetic ``gen_`` CSV registry (``REGISTRY_C``, ``DATA_C``,
  ``SPEC_C``): the bytes of its ``analytic_input.csv``; and its
  ``data_manifest.json`` read back, with ``created`` and ``source_path`` set
  to empty strings, and dumped again with
  ``json.dumps(indent=2, sort_keys=False)``. The manifest's keys, their order
  and their values are held; a change of the file's layout alone is not.
* **Pin (d):** the Data Engineer's user message for two locked specs
  (``spec_ho_pred_college_application`` and
  ``spec_psy_els_mathse_calibration``), built on a stand-in object
  (``object.__new__(DataEngineer)``) with the fixed manifest ``MANIFEST_D`` and
  the registry text ``"registry: {}"``, with the output folder's path replaced
  by ``<out>``.

What they do not cover:

* They do not cover HSLS's or ELS's real extracts, the Data Engineer's message
  with a real registry text, or any other spec.

Origin and re-pinning:

* The expected digests were computed by the supervising engineer, not by the
  author of this test, on branch ``b124`` of the engineer's copy (the code
  before batch 55a), with the same construction.
* A later batch whose change reaches what these pins hold must re-pin them,
  which is a class-B change of an expected value.

Synthetic registry, synthetic data, and locked spec fixtures only, in temporary
folders. No model call, no network, no write outside ``tmp_path``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from src import registry_resolver as rr
from src.agents.data_engineer import DataEngineer
from src.data_extraction import extract_analytic_input
from src.dataset_adapter import GeneratedDatasetAdapter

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


EXPECTED_EXTRACT_SHA256 = (
    "2a06d71c34af82693710d748866257fa3a54cb0f84d249d6d660fef7f954ca7d"
)
EXPECTED_MANIFEST_SHA256 = (
    "38ac241de194b99d51c67578ca2590311e49670611f63805182b1a84a9a972d9"
)
EXPECTED_MESSAGE_SHA256: dict[str, str] = {
    "spec_ho_pred_college_application": (
        "b830d1f3fab96d048d657549fdacb6f1e01b105983b0d76eb87da3b12d4c4a4a"
    ),
    "spec_psy_els_mathse_calibration": (
        "ff6224e1e4b0f329d9a29d50e89ea1a8f5c8d251b2d7972c75a420dec0f5057a"
    ),
}

REGISTRY_C: dict[str, Any] = {
    "name": "gen_pins",
    "data_file": "pins.csv",
    "levels": {"student": 6},
    "survey_design": {"replicate_weights": {"available": False}},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {
            "background": [
                {"name": "score", "type": "continuous", "range": [0, 100]},
                {"name": "level", "type": "ordinal", "codebook": {"missing_codes": [99]}},
                {"name": "group", "type": "categorical"},
            ],
        },
    },
}

DATA_C: dict[str, list[Any]] = {
    "passed": [0, 1, 1, 0, 1, 0],
    "score": [50, -9, 75, -3, 88, 12],
    "level": [1, 2, 99, 3, 2, 1],
    "group": ["a", "b", "Missing", "a", "c", "b"],
}

SPEC_C: dict[str, Any] = {
    "outcome_variable": "passed",
    "predictor_set": ["score", "level", "group"],
}

MANIFEST_D: dict[str, Any] = {
    "columns": {
        "alpha": {"reserved_code_cells": {"-7": 21, "-8": 20, "-9": 5}},
        "beta": {"reserved_code_cells": {"-8": 20}},
        "gamma": {"n_missing": 3},
    },
    "derived": {},
}


def _build_data_engineer_message(folder: Path, spec_name: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data_manifest.json").write_text(json.dumps(MANIFEST_D), encoding="utf-8")
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(folder))
    de._extraction = SimpleNamespace(
        path=str(folder / "analytic_input.csv"),
        manifest_path=str(folder / "data_manifest.json"),
        n_rows=100,
        n_columns=3,
        columns=["alpha", "beta", "gamma"],
    )
    de._extraction_failed = None
    de._derived_manifest = lambda: {}
    de._value_label_context = lambda: ""
    spec = json.loads(
        (ROOT / "runs" / "fixtures" / f"{spec_name}.json").read_text(encoding="utf-8")
    )
    message = de._build_user_message(spec, "registry: {}", None)
    return message.replace(str(folder), "<out>")


class TestCsvExtractionPin:
    def test_csv_extract_and_manifest_bytes_unchanged(self, tmp_path: Path) -> None:
        raw = tmp_path / "pins.csv"
        pd.DataFrame(DATA_C).to_csv(raw, index=False)
        result = extract_analytic_input(
            dataset_name="gen_pins",
            raw_path=str(raw),
            spec=copy.deepcopy(SPEC_C),
            registry=copy.deepcopy(REGISTRY_C),
            output_dir=str(tmp_path / "out"),
            adapter=GeneratedDatasetAdapter(copy.deepcopy(REGISTRY_C), "ab" * 32),
            run_registry=None,
        )
        extract_bytes = Path(result.path).read_bytes()
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        manifest["created"] = ""
        manifest["source_path"] = ""
        manifest_text = json.dumps(manifest, indent=2, sort_keys=False)

        assert hashlib.sha256(extract_bytes).hexdigest() == EXPECTED_EXTRACT_SHA256
        assert (
            hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
            == EXPECTED_MANIFEST_SHA256
        )


class TestDataEngineerMessagePins:
    @pytest.mark.parametrize(
        "spec_name",
        [
            "spec_ho_pred_college_application",
            "spec_psy_els_mathse_calibration",
        ],
    )
    def test_data_engineer_user_message_bytes_unchanged(
        self, tmp_path: Path, spec_name: str
    ) -> None:
        message = _build_data_engineer_message(tmp_path / spec_name, spec_name)
        assert message.count("<out>") == 3
        assert (
            hashlib.sha256(message.encode("utf-8")).hexdigest()
            == EXPECTED_MESSAGE_SHA256[spec_name]
        )
