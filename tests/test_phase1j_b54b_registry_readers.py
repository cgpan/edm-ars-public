"""Batch 54b: the readers at VERIFYING ask the resolver first (sites 4 to 7).

Site 4 is ``tables._registry_dataset`` (with ``_registry_candidates``), site 5
``name_labels.load_registry_labels``, site 6 ``name_labels._item_code_labels``
(both through ``_dataset_files``) and site 7 ``invariants.check_design_conformance``.
While a run registry is active each takes a fresh parse of the checked bytes
from the resolver and keeps its own handling of the parsed file; no
hand-written file is read, also for a site asked for no name (the note's
point 5). With none active, each runs its present code. A site that knows its
run folder refuses a registry of another folder (point 4); the label caches
key a run registry by its sha256 (R3); and sites 4 and 7 read the active
registry whatever data_report.json names (point 11, and for site 4 the block
"After 54b's build", point 2), site 7 alone recording a name that differs.

Synthetic registries only, named ``gen_...``, with neutral lower-case names, in
temporary folders. No model, no network, no data file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import name_labels, numbers, tables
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


#: The run's own registry. Its variables are flagged derived (lower-case names),
#: so the prose labels take them as name_labels takes a derived variable.
REGISTRY: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "demo.csv",
    "levels": {"student": 40},
    "survey_design": {
        "weights": {"available": False, "reason": "the demo file carries no weight"},
        "cluster": {"available": False},
        "replicate_weights": {"available": False},
    },
    "variables": {
        "outcomes": [
            {"name": "passed_final", "label": "Passed the final course", "type": "binary", "derived": True},
        ],
        "predictors": {
            "background": [
                {
                    "name": "score_total",
                    "label": "Total score on the entry test",
                    "type": "continuous",
                    "derived": True,
                },
                {"name": "attendance", "label": "Share of school days attended", "type": "continuous", "derived": True},
            ],
        },
    },
    "item_banks": {
        "interest": {
            "items": ["item_alpha", "item_beta"],
            "item_labels": {"item_alpha": "enjoys the subject", "item_beta": "sees the subject as useful"},
        },
    },
}

#: A hand-written file under the run registry's name, which no site may read
#: while the run registry is active. Its design declares weights and clusters,
#: so a design check that read it would flag no weight claim.
DECOY: dict[str, Any] = {
    "name": "gen_demo",
    "survey_design": {"weights": {"available": True}, "cluster": {"available": True}},
    "variables": {
        "outcomes": [
            {"name": "passed_final", "label": "Decoy outcome never read", "derived": True},
            {"name": "score_total", "label": "Decoy score never read", "derived": True},
            {"name": "attendance", "label": "Decoy attendance never read", "derived": True},
        ],
    },
    "item_banks": {"interest": {"items": ["item_alpha"], "item_labels": {"item_alpha": "decoy wording never read"}}},
}

#: A hand-written file of another name: what the present code reads with none active.
PLAIN: dict[str, Any] = {
    "name": "plainset",
    "survey_design": {"weights": {"available": False, "reason": "plain"}},
    "variables": {
        "outcomes": [{"name": "plain_outcome", "label": "Plain outcome of the hand-written file", "derived": True}],
    },
    "item_banks": {"plain": {"items": ["item_plain"], "item_labels": {"item_plain": "plain item wording"}}},
}


def dump(content: Any) -> bytes:
    return yaml.safe_dump(content, sort_keys=False).encode("utf-8")


@pytest.fixture()
def folders(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    """A run folder with its registry.yaml, another run folder, and hand-written decoys.

    The cwd is a folder whose data_registry/datasets/ holds the decoy and the
    plain file, so the present code of sites 4 and 7 (which look there) and
    name_labels.REGISTRY_DIR (patched to it) see only them.
    """
    run = tmp_path / "run"
    run.mkdir()
    data = dump(REGISTRY)
    (run / "registry.yaml").write_bytes(data)
    record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest(), "source": "given.yaml"}
    other = tmp_path / "other_run"
    other.mkdir()
    root = tmp_path / "cwd"
    hand = root / "data_registry" / "datasets"
    hand.mkdir(parents=True)
    (hand / "gen_demo.yaml").write_bytes(dump(DECOY))
    (hand / "plainset.yaml").write_bytes(dump(PLAIN))
    monkeypatch.chdir(root)
    return SimpleNamespace(run=run, record=record, other=other, root=root, hand=hand)


class TestTheFolderOfASiteAskedByName:
    """registry_for_name's output_dir (batch 54b; the note's point 4)."""

    def test_with_none_active_it_gives_none_whatever_it_is_asked(self, folders) -> None:
        assert rr.registry_for_name("gen_demo", output_dir=str(folders.other)) is None
        assert rr.registry_for_name(None, output_dir=str(folders.run)) is None
        assert rr.registry_for_name("plainset") is None

    def test_the_run_folder_is_served_by_any_spelling_that_resolves_to_it(self, folders) -> None:
        alias = folders.other.parent / "alias_of_run"
        alias.symlink_to(folders.run, target_is_directory=True)
        with rr.activated(folders.run, folders.record):
            for given in (str(folders.run), folders.run, str(alias), str(folders.run) + os.sep):
                assert rr.registry_for_name("gen_demo", output_dir=given) == REGISTRY
                assert rr.registry_for_name(None, output_dir=given) == REGISTRY

    def test_a_folder_of_another_run_is_refused_before_the_name(self, folders) -> None:
        with rr.activated(folders.run, folders.record):
            for name in ("gen_demo", None, "plainset"):
                with pytest.raises(rr.RunRegistryError, match="a registry of another run is never read"):
                    rr.registry_for_name(name, output_dir=str(folders.other))

    def test_without_a_folder_only_the_name_is_checked_as_in_54a(self, folders) -> None:
        with rr.activated(folders.run, folders.record):
            for given in (None, ""):
                assert rr.registry_for_name("gen_demo", output_dir=given) == REGISTRY
                assert rr.registry_for_name(None, output_dir=given) == REGISTRY
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    rr.registry_for_name("plainset", output_dir=given)
            assert rr.registry_for_name("gen_demo") == REGISTRY

    def test_each_answer_is_a_fresh_parse(self, folders) -> None:
        with rr.activated(folders.run, folders.record):
            first = rr.registry_for_name(None, output_dir=str(folders.run))
            first["variables"]["outcomes"].clear()
            assert rr.registry_for_name(None, output_dir=str(folders.run)) == REGISTRY


@pytest.fixture()
def marked_canonical(monkeypatch):
    """Site 4's own handling marks what it handled, to show the site keeps it."""
    real = tables._with_canonical_response_labels

    def mark(registry: Any) -> dict:
        result = dict(real(registry))
        result["made_canonical"] = True
        return result

    monkeypatch.setattr(tables, "_with_canonical_response_labels", mark)


class TestSiteFour:
    """tables._registry_dataset with _registry_candidates (survey S1, site 4)."""

    def test_it_reads_the_run_registry_with_its_own_handling(self, folders, marked_canonical) -> None:
        with rr.activated(folders.run, folders.record):
            got = tables._registry_dataset(str(folders.run), {"dataset": "gen_demo"})
        assert got == dict(REGISTRY, made_canonical=True)

    def test_the_manifest_name_and_no_name_read_the_run_registry(self, folders, marked_canonical) -> None:
        (folders.run / "data_manifest.json").write_text(json.dumps({"dataset": "gen_demo"}), encoding="utf-8")
        expected = dict(REGISTRY, made_canonical=True)
        with rr.activated(folders.run, folders.record):
            assert tables._registry_dataset(str(folders.run), None) == expected
            # no name at all (the note's point 5): the run registry, no hand-written file
            for report in (None, {}, {"dataset": ""}, {"dataset": 7}):
                assert tables._registry_dataset(None, report) == expected

    def test_no_hand_written_file_is_read_while_it_is_active(self, folders, monkeypatch) -> None:
        opened: list[str] = []
        real = tables._read_yaml

        def counting(path: str) -> Any:
            opened.append(path)
            return real(path)

        monkeypatch.setattr(tables, "_read_yaml", counting)
        with rr.activated(folders.run, folders.record):
            tables._registry_dataset(None, {"dataset": "gen_demo"})
            tables.variable_label_map(str(folders.run), {"dataset": "gen_demo"})
            tables.item_bank_map(None, None)
            (folders.run / "registry.yaml").unlink()
            assert tables._registry_dataset(str(folders.run), {"dataset": "gen_demo"})["name"] == "gen_demo"
        assert opened == []
        assert tables._registry_dataset(None, {"dataset": "gen_demo"}) == DECOY
        assert opened and opened[-1].endswith(os.path.join("datasets", "gen_demo.yaml"))

    def test_another_name_reads_the_run_registry(self, folders, marked_canonical) -> None:
        """The note's block "After 54b's build", point 2: site 4 asks with no name, as site 7 does."""
        expected = dict(REGISTRY, made_canonical=True)
        (folders.run / "data_manifest.json").write_text(json.dumps({"dataset": "plainset"}), encoding="utf-8")
        with rr.activated(folders.run, folders.record):
            for report in ({"dataset": "another_dataset"}, {"dataset": "plainset"}, {"dataset": 42}, {"dataset": "gen_other"}):
                assert tables._registry_dataset(str(folders.run), report) == expected
                assert tables._registry_dataset(None, report) == expected
            # the run folder's manifest names a hand-written dataset: still the run registry
            assert tables._registry_dataset(str(folders.run), None) == expected

    def test_another_run_folder_is_refused(self, folders) -> None:
        with rr.activated(folders.run, folders.record):
            for report in ({"dataset": "gen_demo"}, {"dataset": "plainset"}, None):
                with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                    tables._registry_dataset(str(folders.other), report)
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                tables.variable_label_map(str(folders.other), None)
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                tables.item_bank_map(str(folders.other), {"dataset": "gen_demo"})

    def test_a_generated_report_naming_another_dataset_gets_the_run_labels_everywhere(
        self, folders, monkeypatch
    ) -> None:
        """No refusal, no fallback to raw names, no hand-written file read, through every caller."""
        from src import derived_metrics, figure_contract, reader_labels

        twin = dict(copy.deepcopy(REGISTRY), name="gen_twin")
        (folders.hand / "gen_twin.yaml").write_bytes(dump(twin))
        by_name = {"dataset": "gen_twin"}
        factors = {"F1": ["item_alpha", "item_beta"]}
        expected = {
            "labels": tables.variable_label_map(None, by_name),
            "banks": tables.item_bank_map(None, by_name),
            "reader": reader_labels.reader_label_map(None, by_name),
            "factors": figure_contract._factor_names(None, by_name, factors),
        }
        assert expected["labels"] and expected["banks"] and expected["reader"]
        assert expected["factors"] == {"F1": "Interest"}
        opened: list[str] = []
        real = tables._read_yaml

        def counting(path: str) -> Any:
            opened.append(path)
            return real(path)

        monkeypatch.setattr(tables, "_read_yaml", counting)
        for reported in ("another_dataset", "plainset", 42):
            (folders.run / "data_report.json").write_text(json.dumps({"dataset": reported}), encoding="utf-8")
            report = json.loads((folders.run / "data_report.json").read_text(encoding="utf-8"))
            with rr.activated(folders.run, folders.record):
                assert tables.variable_label_map(str(folders.run), report) == expected["labels"]
                assert tables.item_bank_map(str(folders.run), report) == expected["banks"]
                assert reader_labels._registry_data(str(folders.run), report) == REGISTRY
                assert reader_labels.reader_label_map(str(folders.run), report) == expected["reader"]
                assert figure_contract._registry_labels(str(folders.run), report) == expected["labels"]
                assert figure_contract._factor_names(str(folders.run), report, factors) == expected["factors"]
                assert derived_metrics._variable_labels(str(folders.run), report) == expected["labels"]
                # write_tables reads data_report.json itself; a refusal there would stop the stage
                assert isinstance(tables.write_tables({}, str(folders.run)), list)
        assert opened == []

    def test_site_seven_records_the_name_once_and_site_four_records_nothing(self, folders) -> None:
        from src import derived_metrics, figure_contract, reader_labels
        from src.invariants import check_design_conformance, run_invariants

        def state() -> dict:
            return {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in folders.run.iterdir()}

        for reported, shown in (("another_dataset", "another_dataset"), ("plainset", "plainset"), (42, "42")):
            a_run_folder(folders.run, {"dataset": reported})
            report = json.loads((folders.run / "data_report.json").read_text(encoding="utf-8"))
            before = state()
            with rr.activated(folders.run, folders.record):
                tables.variable_label_map(str(folders.run), report)
                tables.item_bank_map(str(folders.run), report)
                reader_labels.reader_label_map(str(folders.run), report)
                figure_contract._registry_labels(str(folders.run), report)
                derived_metrics._variable_labels(str(folders.run), report)
                after = state()
                battery = run_invariants(str(folders.run), checks=[check_design_conformance])
            assert after == before
            assert [(item.code, item.severity) for item in battery] == [
                ("DESIGN_WEIGHT_CLAIM_UNSUPPORTED", "critical"),
                ("INV_DESIGN_DATASET_MISMATCH", "minor"),
            ]
            assert battery[1].evidence == {"data_report_dataset": shown, "run_registry": "gen_demo"}

    def test_with_none_active_the_same_report_reads_by_name(self, folders) -> None:
        from src import derived_metrics, figure_contract, reader_labels

        plain_labels = tables.variable_label_map(None, {"dataset": "plainset"})
        assert "plain_outcome" in plain_labels
        for reported, labels, registry in (
            ("plainset", plain_labels, PLAIN),
            ("another_dataset", {}, {}),
            (42, {}, {}),
        ):
            (folders.run / "data_report.json").write_text(json.dumps({"dataset": reported}), encoding="utf-8")
            report = json.loads((folders.run / "data_report.json").read_text(encoding="utf-8"))
            assert tables.variable_label_map(str(folders.run), report) == labels
            assert figure_contract._registry_labels(str(folders.run), report) == labels
            assert derived_metrics._variable_labels(str(folders.run), report) == labels
            assert reader_labels._registry_data(str(folders.run), report) == registry

    def test_with_none_active_it_runs_its_present_code(self, folders) -> None:
        assert tables._registry_dataset(None, {"dataset": "plainset"}) == PLAIN
        assert tables._registry_dataset(None, {"dataset": "gen_demo"}) == DECOY
        assert tables._registry_dataset(None, {"dataset": "nothing_here"}) == {}
        for report in (None, {}, {"dataset": ""}, {"dataset": 7}):
            assert tables._registry_dataset(None, report) == {}
        assert tables._registry_dataset(str(folders.other), None) == {}
        (folders.other / "data_manifest.json").write_text(json.dumps({"dataset": "plainset"}), encoding="utf-8")
        assert tables._registry_dataset(str(folders.other), None) == PLAIN

    def test_its_labels_are_the_ones_a_hand_written_copy_would_give(self, folders) -> None:
        twin = dict(copy.deepcopy(REGISTRY), name="gen_twin")
        (folders.hand / "gen_twin.yaml").write_bytes(dump(twin))
        present_labels = tables.variable_label_map(None, {"dataset": "gen_twin"})
        present_banks = tables.item_bank_map(None, {"dataset": "gen_twin"})
        assert present_labels and present_banks
        with rr.activated(folders.run, folders.record):
            labels = tables.variable_label_map(str(folders.run), {"dataset": "gen_demo"})
            banks = tables.item_bank_map(None, {"dataset": "gen_demo"})
        assert labels == present_labels
        assert banks == present_banks
        assert not any("decoy" in str(value).lower() for value in labels.values())

    def test_reader_labels_and_the_figure_labels_go_through_it(self, folders) -> None:
        from src import figure_contract, reader_labels

        with rr.activated(folders.run, folders.record):
            via_reader = reader_labels._registry_data(str(folders.run), {"dataset": "gen_demo"})
            via_figures = figure_contract._registry_labels(str(folders.run), {"dataset": "gen_demo"})
            expected_labels = tables.variable_label_map(str(folders.run), {"dataset": "gen_demo"})
            # These two callers catch every error, as before batch 54b: a refusal
            # there leaves the labels empty (labels fall back to names).
            assert reader_labels._registry_data(str(folders.other), {"dataset": "gen_demo"}) == {}
            assert figure_contract._registry_labels(str(folders.other), {"dataset": "gen_demo"}) == {}
        assert via_reader == REGISTRY
        assert via_figures == expected_labels and via_figures


@pytest.fixture()
def hand_written(folders, monkeypatch) -> SimpleNamespace:
    """name_labels reads the decoy folder, with label caches of this test's own."""
    monkeypatch.setattr(name_labels, "REGISTRY_DIR", folders.hand)
    monkeypatch.setattr(name_labels, "_REGISTRY_CACHE", {})
    monkeypatch.setattr(name_labels, "_ITEM_LABEL_CACHE", {})
    twin = dict(copy.deepcopy(REGISTRY), name="gen_twin")
    (folders.hand / "gen_twin.yaml").write_bytes(dump(twin))
    return folders


@pytest.fixture()
def reads(hand_written, monkeypatch) -> list[str]:
    """The names of the hand-written files name_labels reads."""
    seen: list[str] = []
    real = Path.read_text

    def recording(self: Path, *args: Any, **kwargs: Any) -> str:
        if str(self).startswith(str(hand_written.hand)):
            seen.append(self.name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording)
    return seen


def twin_labels() -> tuple[dict, dict]:
    """The labels the present code gives a hand-written copy of the run registry."""
    assert rr.active() is None
    variables = name_labels.load_registry_labels("gen_twin")
    items = name_labels._item_code_labels("gen_twin")
    assert variables and items
    return variables, items


class TestSitesFiveAndSix:
    """name_labels.load_registry_labels and _item_code_labels through _dataset_files."""

    def test_they_read_the_run_registry_for_its_own_name_and_for_none(self, hand_written) -> None:
        variables, items = twin_labels()
        with rr.activated(hand_written.run, hand_written.record):
            for dataset in ("gen_demo", None):
                assert name_labels.load_registry_labels(dataset) == variables
                assert name_labels._item_code_labels(dataset) == items
            assert name_labels.registry_label("score_total", "gen_demo") == variables["score_total"]
            assert name_labels.registry_label("attendance") == variables["attendance"]
        assert not any("decoy" in label.lower() for label in list(variables.values()) + list(items.values()))

    def test_no_hand_written_file_is_read_while_it_is_active(self, hand_written, reads) -> None:
        twin_labels()
        reads.clear()
        with rr.activated(hand_written.run, hand_written.record):
            name_labels.load_registry_labels("gen_demo")
            name_labels.load_registry_labels(None)
            name_labels._item_code_labels(None)
            name_labels.identifier_labels(None, "gen_demo")
            name_labels.identifier_labels(None, None)
            name_labels.key_label("results.coefficients.attendance")
            name_labels.clean_item_codes_in_prose("The item item_alpha was kept.", dataset="gen_demo")
            assert name_labels._dataset_files(None) == []
            assert name_labels._dataset_files("gen_demo") == []
        assert reads == []
        name_labels.load_registry_labels(None)
        assert sorted(reads) == ["gen_demo.yaml", "gen_twin.yaml", "plainset.yaml"]

    def test_its_item_wording_is_squashed_as_a_hand_written_one_is(self, hand_written) -> None:
        spaced = copy.deepcopy(REGISTRY)
        spaced["item_banks"]["interest"]["item_labels"]["item_alpha"] = "  enjoys   the\nsubject  "
        data = dump(spaced)
        (hand_written.run / "registry.yaml").write_bytes(data)
        record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}
        with rr.activated(hand_written.run, record):
            items = name_labels._item_code_labels("gen_demo")
        assert items["item_alpha"] == "enjoys the subject"

    def test_another_name_is_refused(self, hand_written) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            for dataset in ("plainset", "gen_twin", "", ["gen_demo"]):
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels.load_registry_labels(dataset)
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels._item_code_labels(dataset)
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels._dataset_files(dataset)

    def test_with_none_active_they_run_their_present_code(self, hand_written) -> None:
        plain = name_labels.load_registry_labels("plainset")
        assert set(plain) == {"plain_outcome", "item_plain"}
        assert plain["plain_outcome"] == name_labels._reader_registry_label(
            "plain_outcome", "Plain outcome of the hand-written file"
        )
        assert name_labels._item_code_labels("plainset") == {"item_plain": "plain item wording"}
        everything = name_labels.load_registry_labels(None)
        assert set(everything) == {
            "passed_final", "score_total", "attendance", "plain_outcome", "item_alpha", "item_beta", "item_plain"
        }
        assert [path.name for path in name_labels._dataset_files(None)] == [
            "gen_demo.yaml", "gen_twin.yaml", "plainset.yaml"
        ]
        assert "decoy" in name_labels.load_registry_labels("gen_demo")["score_total"].lower()
        assert name_labels.load_registry_labels("nothing_here") == {}


class TestTheLabelCaches:
    """R3: a run registry is cached under its sha256."""

    def test_a_run_registry_is_cached_under_its_sha256(self, hand_written) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            name_labels.load_registry_labels("gen_demo")
            name_labels.load_registry_labels(None)
            name_labels._item_code_labels("gen_demo")
        key = (name_labels._RUN_REGISTRY_KEY, hand_written.record["sha256"])
        assert list(name_labels._REGISTRY_CACHE) == [key]
        assert list(name_labels._ITEM_LABEL_CACHE) == [key]

    def test_two_runs_whose_registries_share_a_path_never_share_labels(self, hand_written) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            first = name_labels.load_registry_labels("gen_demo")
            first_items = name_labels._item_code_labels("gen_demo")
        changed = copy.deepcopy(REGISTRY)
        changed["variables"]["predictors"]["background"][0]["label"] = "Total score on the exit test"
        changed["item_banks"]["interest"]["item_labels"]["item_alpha"] = "likes the subject"
        data = dump(changed)
        (hand_written.run / "registry.yaml").write_bytes(data)
        record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}
        assert record["sha256"] != hand_written.record["sha256"]
        with rr.activated(hand_written.run, record):
            second = name_labels.load_registry_labels("gen_demo")
            second_items = name_labels._item_code_labels("gen_demo")
        assert "exit test" in second["score_total"] and "entry test" in first["score_total"]
        assert second_items["item_alpha"] == "likes the subject" != first_items["item_alpha"]
        assert len(name_labels._REGISTRY_CACHE) == 2 and len(name_labels._ITEM_LABEL_CACHE) == 2

    def test_an_entry_made_with_none_active_is_never_served_while_one_is_active(self, hand_written) -> None:
        decoy = name_labels.load_registry_labels("gen_demo")
        decoy_items = name_labels._item_code_labels("gen_demo")
        everything = name_labels.load_registry_labels(None)
        assert "decoy" in decoy["score_total"].lower() and "decoy" in decoy_items["item_alpha"]
        variables, items = twin_labels()
        with rr.activated(hand_written.run, hand_written.record):
            assert name_labels.load_registry_labels("gen_demo") == variables
            assert name_labels.load_registry_labels(None) == variables != everything
            assert name_labels._item_code_labels("gen_demo") == items

    def test_nor_the_reverse(self, hand_written) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            run_labels = name_labels.load_registry_labels("gen_demo")
            run_items = name_labels._item_code_labels(None)
        assert "decoy" in name_labels.load_registry_labels("gen_demo")["score_total"].lower()
        assert name_labels._item_code_labels("gen_demo") == {"item_alpha": "decoy wording never read"}
        assert name_labels.load_registry_labels(None) != run_labels
        assert name_labels._item_code_labels(None) != run_items


class TestNoNameReadsTheRunRegistry:
    """The note's point 5: numbers.py's no-name label call and _dataset_files(None)."""

    def test_the_writer_table_labels_come_from_the_run_registry(self, hand_written) -> None:
        # numbers._writer_label asks key_label for no dataset: with none active it
        # reads every hand-written file (here the decoy and the plain file).
        (hand_written.hand / "gen_twin.yaml").unlink()
        results = {"coefficients": {"attendance": 0.5}}
        present = numbers.inventory(results, None)[0].label
        assert "decoy" in present.lower()
        expected = name_labels._reader_registry_label("attendance", "Share of school days attended")
        with rr.activated(hand_written.run, hand_written.record):
            entry = numbers.inventory(results, None)[0]
        assert entry.source == "results.coefficients.attendance"
        assert "[" + expected + "]" in entry.label and "decoy" not in entry.label.lower()

    def test_the_identifier_labels_for_no_name_and_for_its_name(self, hand_written) -> None:
        variables, _items = twin_labels()
        with rr.activated(hand_written.run, hand_written.record):
            for dataset in (None, "gen_demo"):
                labels = name_labels.identifier_labels(None, dataset)
                assert {name: labels[name] for name in variables} == variables
                assert "plain_outcome" not in labels
            assert name_labels.key_label("results.coefficients.attendance") == variables["attendance"]


@pytest.fixture()
def parses(monkeypatch) -> list[str]:
    """Every parse of a run registry's checked bytes (S1 of 54b's diff review)."""
    seen: list[str] = []
    real = rr._parse

    def counting(data: bytes, where: str) -> dict:
        seen.append(where)
        return real(data, where)

    monkeypatch.setattr(rr, "_parse", counting)
    return seen


class TestTheRulesWithNoParse:
    """S1 of 54b's diff review: the rules on every call, the parse only on a cache miss."""

    def test_the_record_is_checked_with_no_parse(self, hand_written, parses) -> None:
        assert rr.active_for_name("gen_demo") is None
        assert rr.active_for_name(None, output_dir=str(hand_written.other)) is None
        with rr.activated(hand_written.run, hand_written.record):
            parses.clear()  # the activation's own parse is not a site's
            current = rr.active()
            for dataset in ("gen_demo", None):
                assert rr.active_for_name(dataset) is current
                assert rr.active_for_name(dataset, output_dir=str(hand_written.run)) is current
            for dataset in ("plainset", "", ["gen_demo"]):
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    rr.active_for_name(dataset)
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                rr.active_for_name("plainset", output_dir=str(hand_written.other))
            assert name_labels._dataset_files(None) == []
            with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                name_labels._dataset_files("plainset")
            assert parses == []
            # registry_for_name applies the same rules first and parses only what it serves
            with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                rr.registry_for_name("plainset")
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                rr.registry_for_name("gen_demo", output_dir=str(hand_written.other))
            assert parses == []
            assert rr.registry_for_name("gen_demo") == REGISTRY
            assert len(parses) == 1

    def test_many_calls_give_one_parse_for_each_cache(self, hand_written, parses) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            parses.clear()
            first = name_labels.load_registry_labels("gen_demo")
            first_items = name_labels._item_code_labels("gen_demo")
            for _ in range(20):
                for dataset in ("gen_demo", None):
                    assert name_labels.load_registry_labels(dataset) == first
                    assert name_labels._item_code_labels(dataset) == first_items
                    assert name_labels.registry_label("score_total", dataset) == first["score_total"]
                    assert name_labels.identifier_labels(None, dataset)
                assert name_labels.key_label("results.coefficients.attendance") == first["attendance"]
            assert len(parses) == 2

    def test_a_warm_cache_never_skips_the_rules(self, hand_written, parses) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            name_labels.load_registry_labels("gen_demo")
            name_labels._item_code_labels(None)
            warm = len(parses)
            for dataset in ("plainset", "gen_twin", "", ["gen_demo"]):
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels.load_registry_labels(dataset)
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels._item_code_labels(dataset)
                with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                    name_labels.registry_label("score_total", dataset)
            # where a folder is passed (sites 4 and 7), another run's folder is refused as well
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                rr.registry_for_name(None, output_dir=str(hand_written.other))
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                tables._registry_dataset(str(hand_written.other), {"dataset": "gen_demo"})
            assert len(parses) == warm

    def test_two_registries_at_one_path_give_two_parses_and_different_labels(
        self, hand_written, parses
    ) -> None:
        with rr.activated(hand_written.run, hand_written.record):
            parses.clear()
            first = name_labels.load_registry_labels("gen_demo")
            first_items = name_labels._item_code_labels("gen_demo")
            assert name_labels.load_registry_labels("gen_demo") == first
            first_parses = len(parses)
        changed = copy.deepcopy(REGISTRY)
        changed["variables"]["predictors"]["background"][0]["label"] = "Total score on the exit test"
        changed["item_banks"]["interest"]["item_labels"]["item_alpha"] = "likes the subject"
        data = dump(changed)
        (hand_written.run / "registry.yaml").write_bytes(data)
        record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}
        with rr.activated(hand_written.run, record):
            parses.clear()
            second = name_labels.load_registry_labels("gen_demo")
            second_items = name_labels._item_code_labels("gen_demo")
            assert name_labels.load_registry_labels("gen_demo") == second
            second_parses = len(parses)
        assert (first_parses, second_parses) == (2, 2)
        assert "entry test" in first["score_total"] and "exit test" in second["score_total"]
        assert first_items["item_alpha"] != second_items["item_alpha"] == "likes the subject"

    def test_numbers_inventory_over_many_results_makes_one_parse(self, hand_written, parses) -> None:
        leaves = {"leaf" + chr(97 + index): float(index) for index in range(26)}
        results = {"coefficients": dict(leaves, attendance=0.5)}
        with rr.activated(hand_written.run, hand_written.record):
            parses.clear()
            entries = numbers.inventory(results, None)
        assert len(entries) == 27
        assert len(parses) == 1


PAPER = "\\documentclass{acmart}\n\\begin{document}\n%s\n\\end{document}\n"
WEIGHTED_CLAIM = "We report survey-weighted prevalence estimates."


def a_run_folder(folder: Path, report: Any) -> Path:
    """A paper with a weighted claim, and data_report.json (none when report is None)."""
    (folder / "paper.tex").write_text(PAPER % WEIGHTED_CLAIM, encoding="utf-8")
    if report is not None:
        (folder / "data_report.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def design_codes(folder: Path) -> list[str]:
    from src.invariants import RunArtifacts, check_design_conformance

    return [item.code for item in check_design_conformance(RunArtifacts(str(folder)))]


class TestSiteSeven:
    """invariants.check_design_conformance (survey S1, site 7; the note's point 11)."""

    def test_it_reads_the_run_registry_whatever_the_report_names(self, folders) -> None:
        from src.invariants import RunArtifacts, check_design_conformance

        for report in ({"dataset": "gen_demo"}, {}, {"dataset": ""}, None):
            (folders.run / "data_report.json").unlink(missing_ok=True)
            a_run_folder(folders.run, report)
            with rr.activated(folders.run, folders.record):
                flagged = check_design_conformance(RunArtifacts(str(folders.run)))
            assert [item.code for item in flagged] == ["DESIGN_WEIGHT_CLAIM_UNSUPPORTED"], report
            assert "the demo file carries no weight" in flagged[0].message
            assert flagged[0].evidence == {"dataset": "gen_demo"}

    def test_a_name_that_differs_is_recorded_on_its_own(self, folders) -> None:
        from src.invariants import RunArtifacts, check_design_conformance

        for reported, shown in (("plainset", "plainset"), (42, "42")):
            a_run_folder(folders.run, {"dataset": reported})
            with rr.activated(folders.run, folders.record):
                flagged = check_design_conformance(RunArtifacts(str(folders.run)))
            assert [item.code for item in flagged] == [
                "INV_DESIGN_DATASET_MISMATCH",
                "DESIGN_WEIGHT_CLAIM_UNSUPPORTED",
            ]
            mismatch = flagged[0]
            assert mismatch.severity == "minor"
            assert mismatch.evidence == {"data_report_dataset": shown, "run_registry": "gen_demo"}
            assert repr(shown) in mismatch.message and "'gen_demo'" in mismatch.message
            assert mismatch.artifact == RunArtifacts(str(folders.run)).output_dir
            assert "the demo file carries no weight" in flagged[1].message
            assert "plain" not in flagged[1].message.replace("plainset", "")

    def test_no_hand_written_file_is_read_while_it_is_active(self, folders, monkeypatch) -> None:
        seen: list[str] = []
        real = Path.read_text

        def recording(self: Path, *args: Any, **kwargs: Any) -> str:
            if "data_registry" in str(self):
                seen.append(self.name)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", recording)
        a_run_folder(folders.run, {"dataset": "gen_demo"})
        with rr.activated(folders.run, folders.record):
            design_codes(folders.run)
            (folders.run / "registry.yaml").unlink()
            assert design_codes(folders.run) == ["DESIGN_WEIGHT_CLAIM_UNSUPPORTED"]
        assert seen == []
        # With none active the same folder reads the hand-written decoy, whose
        # design declares weights, so the claim is not flagged.
        assert design_codes(folders.run) == []
        assert seen == ["gen_demo.yaml"]

    def test_a_registry_of_another_run_folder_is_refused(self, folders) -> None:
        from src.invariants import RunArtifacts, check_design_conformance, run_invariants

        a_run_folder(folders.other, {"dataset": "gen_demo"})
        with rr.activated(folders.run, folders.record):
            with pytest.raises(rr.RunRegistryError, match="a registry of another run is never read"):
                check_design_conformance(RunArtifacts(str(folders.other)))
            battery = run_invariants(str(folders.other), checks=[check_design_conformance])
        assert [item.code for item in battery] == ["INV_CHECK_ERROR"]
        assert "a registry of another run is never read" in battery[0].message

    def test_with_none_active_it_runs_its_present_code(self, folders) -> None:
        from src.invariants import RunArtifacts, check_design_conformance

        a_run_folder(folders.run, {"dataset": "plainset"})
        flagged = check_design_conformance(RunArtifacts(str(folders.run)))
        assert [item.code for item in flagged] == ["DESIGN_WEIGHT_CLAIM_UNSUPPORTED"]
        assert "Declared reason: plain" in flagged[0].message
        assert flagged[0].evidence == {"dataset": "plainset"}
        a_run_folder(folders.run, {"dataset": "gen_demo"})
        assert design_codes(folders.run) == []
        for report in ({}, {"dataset": "nothing_here"}):
            a_run_folder(folders.run, report)
            assert design_codes(folders.run) == ["INV_DESIGN_CHECK_SKIPPED"]

    def test_a_nested_output_folder_is_bound_by_its_run_dir(self, folders) -> None:
        """C2 of 54b's diff review: site 7 passes a.run_dir, not a.output_dir."""
        from src.invariants import RunArtifacts, check_design_conformance

        nested = folders.run / "output"
        nested.mkdir()
        a_run_folder(nested, {"dataset": "gen_demo"})
        with rr.activated(folders.run, folders.record):
            artifacts = RunArtifacts(str(folders.run))
            assert artifacts.output_dir != artifacts.run_dir
            flagged = check_design_conformance(artifacts)
        assert [item.code for item in flagged] == ["DESIGN_WEIGHT_CLAIM_UNSUPPORTED"]
        assert "the demo file carries no weight" in flagged[0].message
        assert flagged[0].artifact == artifacts.output_dir

    def test_the_battery_carries_the_mismatch(self, folders) -> None:
        from src.invariants import CHECKS, check_design_conformance, run_invariants

        assert check_design_conformance in CHECKS
        a_run_folder(folders.run, {"dataset": "plainset"})
        with rr.activated(folders.run, folders.record):
            battery = run_invariants(str(folders.run), checks=[check_design_conformance])
        assert [(item.code, item.severity) for item in battery] == [
            ("DESIGN_WEIGHT_CLAIM_UNSUPPORTED", "critical"),
            ("INV_DESIGN_DATASET_MISMATCH", "minor"),
        ]
