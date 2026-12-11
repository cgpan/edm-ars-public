"""Batch 54b, the note's point 13: the labels a present run gets, pinned before and after.

With no run registry active, ``numbers.inventory``, ``name_labels.identifier_labels``
and ``tables.variable_label_map`` read the hand-written registries as they are
(and ``name_labels._item_code_labels``, which site 6 also reads). Batch 54b makes
sites 4 to 7 ask the resolver first; these pins hold what a run without a run
registry gets, on the code before the batch (branch b122) and after it.

Each pin is the sha256 of the labels in their order, computed on the code before
the batch with the hand-written registries as they are, so no variable name and
no dataset name is written here: the names are read from the registry files
when the test runs. A changed hand-written registry changes a pin; that is a
change for present runs and needs its own decision, not a new pin.

No model, no network, no data file; nothing is written outside tmp_path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import name_labels, numbers, tables
from src import registry_resolver as rr

ROOT = Path(__file__).resolve().parent.parent
HAND_WRITTEN = ROOT / "data_registry" / "datasets"

#: Computed on branch b122 (the code before batch 54b), with the hand-written
#: registries as they are. ``files`` is the number of ``*.yaml`` files the
#: pins read; the others are sha256 digests of the labels in order.
PINS: dict[str, Any] = {
    "files": 6,
    "identifier_labels": "0c791b69c88ceb3cec15f763b101c999296be0f33e1c79daac9d9d688f89fe0a",
    "identifier_labels_with_results": "cdff18922a445a72613e7dcb81628d6b7a17c7603cafe51fab11920c85a6b14d",
    "item_code_labels": "75671ddaa9d219b02bcab4eb72ee7babded3c16abc840b9f357d46418fcd8981",
    "variable_label_map": "aa2561a25d72cda8ff58691e3331c50530795f31abce0313c87a771399ebffbc",
    "variable_label_map_by_manifest": "aa2561a25d72cda8ff58691e3331c50530795f31abce0313c87a771399ebffbc",
    "inventory": "83787a4bf25e76493e97c4c6eae061f9df9e583d18778a3c1c2bfc2714b82146",
    "inventory_entries": 4180,
}


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails (the note's point 4)."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


@pytest.fixture(autouse=True)
def fresh_label_caches(monkeypatch):
    """Each pin is computed from the files, never from what an earlier test cached."""
    monkeypatch.setattr(name_labels, "_REGISTRY_CACHE", {})
    monkeypatch.setattr(name_labels, "_ITEM_LABEL_CACHE", {})


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def stems() -> list[str]:
    """The hand-written registries' dataset names, read from the folder."""
    return sorted(path.stem for path in HAND_WRITTEN.glob("*.yaml"))


def registry_variable_names() -> list[str]:
    """Every name under ``variables`` in the hand-written registries, read from the files."""
    names: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            name = node.get("name")
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(HAND_WRITTEN.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        walk(payload.get("variables") if isinstance(payload, dict) else None)
    return sorted(names)


#: Result keys with underscores, which identifier_labels adds as written-out labels.
RESULTS_WITH_LEAVES: dict[str, Any] = {
    "primary_metric": {"test_auc": 0.7, "baseline_rate": 0.3},
    "all_models": [{"model_name": "logistic_regression", "test_metrics": {"brier_score": 0.2}}],
}


def compute_pins(folder: Path) -> dict[str, Any]:
    """The labels each pinned function gives with no run registry active.

    ``folder`` holds the run folders the manifest variant writes (a tmp_path).
    """
    names = stems()
    pins: dict[str, Any] = {"files": len(names)}
    pins["identifier_labels"] = digest(
        [list(name_labels.identifier_labels(None, stem).items()) for stem in names]
        + [list(name_labels.identifier_labels(None, None).items())]
    )
    pins["identifier_labels_with_results"] = digest(
        list(name_labels.identifier_labels(RESULTS_WITH_LEAVES, None).items())
    )
    pins["item_code_labels"] = digest(
        [list(name_labels._item_code_labels(stem).items()) for stem in names]
        + [list(name_labels._item_code_labels(None).items())]
    )
    pins["variable_label_map"] = digest(
        [list(tables.variable_label_map(None, {"dataset": stem}).items()) for stem in names]
    )
    by_manifest = []
    for index, stem in enumerate(names):
        run = folder / ("run_" + str(index))
        run.mkdir(parents=True, exist_ok=True)
        (run / "data_manifest.json").write_text(json.dumps({"dataset": stem}), encoding="utf-8")
        by_manifest.append(list(tables.variable_label_map(str(run), None).items()))
    pins["variable_label_map_by_manifest"] = digest(by_manifest)
    results = {"coefficients": {name: 0.25 for name in registry_variable_names()}}
    # Every name, not the first MAX_MACROS of them: the labels are pinned, not the cap.
    entries = numbers.inventory(results, None, max_macros=len(results["coefficients"]) + 100)
    pins["inventory"] = digest([[entry.key, entry.label] for entry in entries])
    pins["inventory_entries"] = len(entries)
    return pins


@pytest.fixture(scope="module")
def pins(tmp_path_factory) -> dict[str, Any]:
    """The pins, computed once for the module from fresh caches (put back afterwards)."""
    assert rr.active() is None
    saved = (name_labels._REGISTRY_CACHE, name_labels._ITEM_LABEL_CACHE)
    name_labels._REGISTRY_CACHE, name_labels._ITEM_LABEL_CACHE = {}, {}
    try:
        return compute_pins(tmp_path_factory.mktemp("pins"))
    finally:
        name_labels._REGISTRY_CACHE, name_labels._ITEM_LABEL_CACHE = saved


class TestPresentRunsKeepTheirLabels:
    """With no run registry active, every pinned function gives what it gave before 54b."""

    def test_the_hand_written_registries_read_are_the_ones_pinned(self, pins) -> None:
        assert pins["files"] == PINS["files"]

    def test_identifier_labels(self, pins) -> None:
        assert pins["identifier_labels"] == PINS["identifier_labels"]

    def test_identifier_labels_with_result_leaves(self, pins) -> None:
        assert pins["identifier_labels_with_results"] == PINS["identifier_labels_with_results"]

    def test_item_code_labels(self, pins) -> None:
        assert pins["item_code_labels"] == PINS["item_code_labels"]

    def test_variable_label_map_by_the_report_name(self, pins) -> None:
        assert pins["variable_label_map"] == PINS["variable_label_map"]

    def test_variable_label_map_by_the_manifest(self, pins) -> None:
        assert pins["variable_label_map_by_manifest"] == PINS["variable_label_map_by_manifest"]

    def test_the_inventory_labels(self, pins) -> None:
        assert pins["inventory_entries"] == PINS["inventory_entries"]
        assert pins["inventory"] == PINS["inventory"]

    def test_the_pins_read_labels_at_all(self) -> None:
        """A pin of empty maps would hold whatever the code did; these are not empty."""
        names = stems()
        assert names
        assert name_labels.identifier_labels(None, None)
        assert any(tables.variable_label_map(None, {"dataset": stem}) for stem in names)
        assert any(name_labels._item_code_labels(stem) for stem in names)
        registry = name_labels.load_registry_labels(None)
        assert registry
        named = [name for name in registry_variable_names() if name in registry][:40]
        entries = numbers.inventory({"coefficients": {name: 0.25 for name in named}}, None)
        assert [entry.source.rsplit(".", 1)[-1] for entry in entries] == named
        assert any(registry[name] in entry.label for name, entry in zip(named, entries))
