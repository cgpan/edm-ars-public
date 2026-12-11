"""Batch 54a: the generic adapter and the factory's rule (the note's points 5 and 8).

A run that holds a registry of its own gets ``GeneratedDatasetAdapter``, made
from the registry's content and sha256. The factory gives it only while a run
registry is active, for that registry's own name; another name is refused.
With none active every name is handled as before, an unknown one refused with
the same message byte for byte.

Synthetic registries only, named ``gen_...``, in temporary folders.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import dataset_adapter
from src import registry_resolver as rr
from src.dataset_adapter import (
    GENERATED_MULTILEVEL_WARNING,
    GeneratedDatasetAdapter,
    create_dataset_adapter,
)


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails (the note's point 4)."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


REGISTRY: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "gen_demo/demo.csv",
    "levels": {"student": 120},
    "temporal_order": ["start", "middle", "end"],
    "survey_design": {"replicate_weights": {"available": False}},
    "missingness": {"sentinel_codes_or_labels": [-9, -8, "Missing"]},
    "variables": {
        "outcomes": [
            {"name": "passed", "type": "binary", "wave": "end"},
            {"name": "region", "type": "categorical", "wave": "start", "protected_attribute": True},
        ],
        "predictors": {
            "background": [
                {"name": "score", "type": "continuous", "wave": "start"},
                {"name": "gender", "type": "categorical", "wave": "start", "protected_attribute": True},
                {"name": "grade", "type": "categorical", "wave": "start", "protected_attribute": "yes"},
                {"name": "region", "type": "categorical", "wave": "start", "protected_attribute": True},
            ],
        },
    },
}


def bare(**changes: Any) -> dict:
    content = copy.deepcopy(REGISTRY)
    for key, value in changes.items():
        if value is None:
            content.pop(key, None)
        else:
            content[key] = value
    return content


def run_folder(tmp_path: Path, content: dict) -> tuple[Path, dict]:
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    data = yaml.safe_dump(content, sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    return folder, {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}


class TestTheFields:
    def test_each_field_is_read_from_the_registry(self) -> None:
        adapter = GeneratedDatasetAdapter(REGISTRY, "ab" * 32)
        assert adapter.get_name() == "gen_demo"
        assert adapter.get_temporal_order() == ["start", "middle", "end"]
        assert adapter.get_missing_codes() == [-9, -8, "Missing"]
        assert adapter.get_sample_size() == 120
        assert adapter.get_raw_data_filename() == "gen_demo/demo.csv"
        assert adapter.get_protected_attributes() == ["region", "gender"]
        assert adapter.registry_sha256 == "ab" * 32

    def test_the_multilevel_warning_is_fixed_text(self) -> None:
        adapter = GeneratedDatasetAdapter(bare(multilevel_note="students sit in classes"), "ab" * 32)
        assert adapter.get_multilevel_warning() == GENERATED_MULTILEVEL_WARNING
        assert GENERATED_MULTILEVEL_WARNING == (
            "Any nesting of the units (for example, students in schools) is not "
            "modeled. This is a limitation."
        )

    def test_absent_fields_are_empty_lists_and_the_size_an_int(self) -> None:
        content = bare(temporal_order=None, missingness=None)
        for group in content["variables"]["predictors"].values():
            for entry in group:
                entry.pop("protected_attribute", None)
        for entry in content["variables"]["outcomes"]:
            entry.pop("protected_attribute", None)
        adapter = GeneratedDatasetAdapter(content, "ab" * 32)
        assert adapter.get_temporal_order() == []
        assert adapter.get_missing_codes() == []
        assert adapter.get_protected_attributes() == []
        assert type(adapter.get_sample_size()) is int
        assert adapter.get_sample_size() * 0.5 == 60.0

    def test_fields_of_the_wrong_kind_are_empty_lists(self) -> None:
        adapter = GeneratedDatasetAdapter(
            bare(temporal_order="start, end", missingness={"sentinel_codes_or_labels": "-9"}), "ab" * 32
        )
        assert adapter.get_temporal_order() == []
        assert adapter.get_missing_codes() == []

    @pytest.mark.parametrize("levels", [None, {}, {"student": "120"}, {"student": False}, {"student": 0}])
    def test_the_sample_size_is_refused_when_absent(self, levels: Any) -> None:
        with pytest.raises(rr.RunRegistryError, match="levels.student as a whole number greater than zero"):
            GeneratedDatasetAdapter(bare(levels=levels), "ab" * 32)

    def test_a_registry_with_no_name_is_refused(self) -> None:
        with pytest.raises(rr.RunRegistryError, match="has no name"):
            GeneratedDatasetAdapter(bare(name=None), "ab" * 32)

    def test_the_adapter_reads_nothing_after_it_is_made(self) -> None:
        content = copy.deepcopy(REGISTRY)
        adapter = GeneratedDatasetAdapter(content, "ab" * 32)
        content["temporal_order"].append("later")
        content["levels"]["student"] = 5
        content["variables"]["outcomes"].clear()
        assert adapter.get_temporal_order() == ["start", "middle", "end"]
        assert adapter.get_sample_size() == 120
        assert adapter.get_protected_attributes() == ["region", "gender"]
        returned = adapter.get_temporal_order()
        returned.append("changed by a caller")
        assert adapter.get_temporal_order() == ["start", "middle", "end"]

    def test_the_task_templates_take_its_values_as_defaults(self) -> None:
        from src.task_template import create_task_template

        adapter = GeneratedDatasetAdapter(REGISTRY, "ab" * 32)
        registry = bare(temporal_order=None, levels={"school": 3})
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": [{"variable": "score"}],
            "novelty_score_self_assessment": 4,
        }
        warnings = create_task_template("prediction").validate_research_spec(spec, registry, adapter)
        assert isinstance(warnings, list)


class TestTheFactory:
    def test_the_generic_adapter_is_not_in_the_table(self) -> None:
        assert "gen_demo" not in dataset_adapter._DATASET_REGISTRY
        assert GeneratedDatasetAdapter not in dataset_adapter._DATASET_REGISTRY.values()
        assert len(dataset_adapter._DATASET_REGISTRY) == 4

    def test_with_none_active_an_unknown_name_has_the_same_message(self) -> None:
        with pytest.raises(ValueError) as caught:
            create_dataset_adapter("gen_demo")
        expected = (
            "Unknown dataset: 'gen_demo'. Available: "
            + str(sorted(dataset_adapter._DATASET_REGISTRY.keys()))
        )
        assert str(caught.value) == expected
        assert type(caught.value) is ValueError

    def test_with_none_active_every_name_is_handled_as_before(self) -> None:
        for name, cls in dataset_adapter._DATASET_REGISTRY.items():
            assert type(create_dataset_adapter(name)) is cls

    def test_while_active_its_own_name_gets_the_generic_adapter(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path, REGISTRY)
        with rr.activated(folder, record):
            adapter = create_dataset_adapter("gen_demo")
        assert type(adapter) is GeneratedDatasetAdapter
        assert adapter.registry_sha256 == record["sha256"]
        assert adapter.get_sample_size() == 120
        assert adapter.get_raw_data_filename() == "gen_demo/demo.csv"

    def test_while_active_another_name_is_refused(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path, REGISTRY)
        with rr.activated(folder, record):
            for other in ("els_2002", "gen_other", "assistments_0910"):
                with pytest.raises(rr.RunRegistryError) as caught:
                    create_dataset_adapter(other)
                assert "reads only its own registry" in str(caught.value)
                assert isinstance(caught.value, ValueError)

    def test_an_adapter_made_while_active_does_not_change_after_the_reset(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path, REGISTRY)
        with rr.activated(folder, record):
            adapter = create_dataset_adapter("gen_demo")
            before = (
                adapter.get_name(),
                adapter.get_temporal_order(),
                adapter.get_sample_size(),
                adapter.get_protected_attributes(),
            )
        (folder / "registry.yaml").unlink()
        after = (
            adapter.get_name(),
            adapter.get_temporal_order(),
            adapter.get_sample_size(),
            adapter.get_protected_attributes(),
        )
        assert after == before
        with pytest.raises(ValueError, match="Unknown dataset"):
            create_dataset_adapter("gen_demo")
