"""Batch 56a-1: step (a) checks for names and clusters, and dataset_texts.

Synthetic registries only, named ``gen_...``, with neutral lower-case variable
names, in temporary folders. No model, no network, no data file.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import dataset_texts as dt
from src import registry_resolver as rr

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
    "data_file": "gen_demo/demo.csv",
    "levels": {"student": 120},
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
                {
                    "name": "gender",
                    "type": "categorical",
                    "wave": "start",
                    "protected_attribute": True,
                },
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


def with_cluster(cluster: Any) -> dict[str, Any]:
    content = registry()
    content["survey_design"]["cluster"] = cluster
    return content


def config_for(tmp_path: Path) -> dict[str, Any]:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    hand = tmp_path / "hand_written"
    (hand / "datasets").mkdir(parents=True, exist_ok=True)
    return {"paths": {"raw_data": str(raw), "data_registry": str(hand)}}


def write(path: Path, content: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def given_file(tmp_path: Path, content: Any = None) -> Path:
    return write(
        tmp_path / "given" / "registry_in.yaml",
        registry() if content is None else content,
    )


def where_shown(tmp_path: Path) -> str:
    return repr(str(tmp_path / "given" / "registry_in.yaml"))


def refusal(tmp_path: Path, content: Any) -> str:
    path = given_file(tmp_path, content)
    with pytest.raises(rr.RunRegistryError) as caught:
        rr.read_given(path, config=config_for(tmp_path))
    message = str(caught.value)
    assert message.endswith("No API call has been made."), message
    return message


def run_folder(tmp_path: Path, content: Any = None) -> tuple[Path, dict[str, str]]:
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    data = yaml.safe_dump(
        registry() if content is None else content,
        sort_keys=False,
    ).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    return folder, {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}


class TestCheckNames:
    @pytest.mark.parametrize(
        "good",
        [
            "Survey 2022 (Grade 8)",
            "Study: Wave 2",
            "A",
            "K-12 panel",
            "Teachers' survey 2.0",
            "x/y",
            "A" * 80,
        ],
    )
    def test_display_name_accepted(self, tmp_path: Path, good: str) -> None:
        path = given_file(tmp_path, registry(display_name=good))
        given = rr.read_given(path, config=config_for(tmp_path))
        assert given.name == "gen_demo"

    def test_display_name_none_and_absent_accepted(self, tmp_path: Path) -> None:
        cfg = config_for(tmp_path)
        assert rr.read_given(given_file(tmp_path, registry()), config=cfg).name == "gen_demo"
        content = registry()
        content["display_name"] = None
        assert rr.read_given(given_file(tmp_path, content), config=cfg).name == "gen_demo"

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            " Survey",
            "Survey ",
            "-Survey",
            "Survey-",
            "Survey\n2022",
            "Survey 2022\n",
            "Survey\t2022",
            "Survey\u00a02022",
            "Survey\u20282022",
            "Survey \u2013 2022",
            "Teachers\u2019 survey",
            "S\u00fcrvey",
            "Survey\u00b2",
            "Survey--2022",
            "Survey''",
            "A" * 81,
            "Survey_2022",
            "Survey {x}",
            "50% sample",
            "A $ sign",
            "A & B",
            "No. #1",
            "a^b",
            "a~b",
            "a\\b",
            '"Survey"',
            "<b>",
            "[x]",
            "a|b",
            123,
            ["Survey"],
            True,
        ],
    )
    def test_display_name_refused(self, tmp_path: Path, bad: Any) -> None:
        content = registry()
        content["display_name"] = bad
        message = refusal(tmp_path, content)
        assert "gives display_name " + repr(bad) + ";" in message

    def test_full_name_accepted(self, tmp_path: Path) -> None:
        cfg = config_for(tmp_path)
        assert (
            rr.read_given(given_file(tmp_path, registry(full_name="A" * 160)), config=cfg).name
            == "gen_demo"
        )
        content = registry()
        content["full_name"] = None
        assert rr.read_given(given_file(tmp_path, content), config=cfg).name == "gen_demo"

    @pytest.mark.parametrize("bad", ["A" * 161, "Full \u2014 name"])
    def test_full_name_refused(self, tmp_path: Path, bad: str) -> None:
        message = refusal(tmp_path, registry(full_name=bad))
        assert "gives full_name " + repr(bad) + ";" in message

    def test_exact_refusal_message_display_name(self, tmp_path: Path) -> None:
        message = refusal(tmp_path, registry(display_name="Survey_2022"))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives display_name 'Survey_2022'; a display name is 1 to 80 characters "
            "of ASCII letters, digits, plain spaces and the marks : ( ) , . / ' -, "
            "begins with a letter or a digit, ends with a letter, a digit or one of "
            ") . ', and holds no doubled - or '. No API call has been made."
        )

    def test_exact_refusal_message_full_name(self, tmp_path: Path) -> None:
        bad = "Full \u2014 name"
        message = refusal(tmp_path, registry(full_name=bad))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives full_name " + repr(bad) + "; a full name is 1 to 160 characters "
            "of ASCII letters, digits, plain spaces and the marks : ( ) , . / ' -, "
            "begins with a letter or a digit, ends with a letter, a digit or one of "
            ") . ', and holds no doubled - or '. No API call has been made."
        )

    def test_display_name_checked_before_full_name(self, tmp_path: Path) -> None:
        message = refusal(tmp_path, registry(display_name="Bad_one", full_name="Bad_two"))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives display_name 'Bad_one'; a display name is 1 to 80 characters "
            "of ASCII letters, digits, plain spaces and the marks : ( ) , . / ' -, "
            "begins with a letter or a digit, ends with a letter, a digit or one of "
            ") . ', and holds no doubled - or '. No API call has been made."
        )


class TestCheckClusters:
    def test_no_cluster_key_accepted(self, tmp_path: Path) -> None:
        given = rr.read_given(given_file(tmp_path, registry()), config=config_for(tmp_path))
        assert given.name == "gen_demo"

    @pytest.mark.parametrize(
        "cluster",
        [
            None,
            {"available": False},
            {
                "available": False,
                "id_variable": None,
                "reconstructed_by": None,
                "reconstructed_from": [],
            },
            {"available": True, "id_variable": "school_code"},
            {"available": True, "id_variable": "a" * 64},
        ],
    )
    def test_accepted_clusters(self, tmp_path: Path, cluster: Any) -> None:
        given = rr.read_given(
            given_file(tmp_path, with_cluster(cluster)),
            config=config_for(tmp_path),
        )
        assert given.name == "gen_demo"

    def test_cluster_not_a_mapping_refused(self, tmp_path: Path) -> None:
        message = refusal(tmp_path, with_cluster(["school_code"]))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + ": survey_design.cluster is not a mapping. No API call has been made."
        )

    @pytest.mark.parametrize("bad", [None, "yes", 1])
    def test_available_not_bool_refused(self, tmp_path: Path, bad: Any) -> None:
        message = refusal(tmp_path, with_cluster({"available": bad}))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + ": survey_design.cluster.available is " + repr(bad)
            + "; write true or false. No API call has been made."
        )

    def test_reconstructed_by_refused(self, tmp_path: Path) -> None:
        message = refusal(
            tmp_path,
            with_cluster({"available": False, "reconstructed_by": "rebuild_codes"}),
        )
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives survey_design.cluster.reconstructed_by; a run registry declares "
            "a cluster only by a column of its own file (available: true and its "
            "id_variable), and clusters rebuilt from other variables are not read "
            "for it. No API call has been made."
        )

    def test_reconstructed_from_refused(self, tmp_path: Path) -> None:
        message = refusal(
            tmp_path,
            with_cluster({"available": False, "reconstructed_from": ["a", "b"]}),
        )
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives survey_design.cluster.reconstructed_from; a run registry declares "
            "a cluster only by a column of its own file (available: true and its "
            "id_variable), and clusters rebuilt from other variables are not read "
            "for it. No API call has been made."
        )

    def test_reconstructed_by_checked_before_reconstructed_from(self, tmp_path: Path) -> None:
        message = refusal(
            tmp_path,
            with_cluster(
                {
                    "available": False,
                    "reconstructed_by": "rebuild_codes",
                    "reconstructed_from": ["a"],
                }
            ),
        )
        assert "gives survey_design.cluster.reconstructed_by;" in message

    @pytest.mark.parametrize(
        "cluster,shown_val",
        [
            ({"available": True}, None),
            ({"available": True, "id_variable": None}, None),
            ({"available": True, "id_variable": "1abc"}, "1abc"),
            ({"available": True, "id_variable": "school code"}, "school code"),
            ({"available": True, "id_variable": "_school"}, "_school"),
            ({"available": True, "id_variable": "sch\u00f6ol"}, "sch\u00f6ol"),
            ({"available": True, "id_variable": "a" * 65}, "a" * 65),
            ({"available": True, "id_variable": 5}, 5),
        ],
    )
    def test_available_true_bad_id_variable_refused(
        self, tmp_path: Path, cluster: dict[str, Any], shown_val: Any
    ) -> None:
        message = refusal(tmp_path, with_cluster(cluster))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " declares survey_design.cluster.available: true, and its id_variable is "
            + repr(shown_val)
            + "; a cluster's id_variable is a column name of 1 to 64 ASCII letters, "
            "digits or underscores, beginning with a letter. No API call has been made."
        )

    @pytest.mark.parametrize(
        "cluster",
        [
            {"available": False, "id_variable": "school_code"},
            {"id_variable": "school_code"},
        ],
    )
    def test_id_variable_without_available_true_refused(
        self, tmp_path: Path, cluster: dict[str, Any]
    ) -> None:
        message = refusal(tmp_path, with_cluster(cluster))
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives survey_design.cluster.id_variable 'school_code' without "
            "available: true; give id_variable only with available: true. "
            "No API call has been made."
        )

    def test_available_checked_before_reconstructed_by(self, tmp_path: Path) -> None:
        message = refusal(
            tmp_path,
            with_cluster({"available": "yes", "reconstructed_by": "rebuild_codes"}),
        )
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + ": survey_design.cluster.available is 'yes'; write true or false. "
            "No API call has been made."
        )


class TestCheckStartOrder:
    def test_value_codes_checked_before_names(self, tmp_path: Path) -> None:
        content = registry(display_name="Bad_name")
        content["variables"]["outcomes"][0]["codebook"] = {"value_codes": "not_a_list"}
        message = refusal(tmp_path, content)
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + ": codebook.value_codes of passed must be a list of numbers or strings. "
            "No API call has been made."
        )

    def test_names_checked_before_clusters(self, tmp_path: Path) -> None:
        content = with_cluster(["not", "a", "mapping"])
        content["display_name"] = "Bad_name"
        message = refusal(tmp_path, content)
        assert message == (
            "The run registry " + where_shown(tmp_path)
            + " gives display_name 'Bad_name'; a display name is 1 to 80 characters "
            "of ASCII letters, digits, plain spaces and the marks : ( ) , . / ' -, "
            "begins with a letter or a digit, ends with a letter, a digit or one of "
            ") . ', and holds no doubled - or '. No API call has been made."
        )


class TestIsGenerated:
    @pytest.mark.parametrize("name", ["gen_demo", "gen_a1"])
    def test_generated_names(self, name: str) -> None:
        assert dt.is_generated(name) is True

    @pytest.mark.parametrize(
        "name",
        [
            "hsls09_public",
            "els_2002",
            "did_els_hsls_panel",
            "assistments_0910",
            "gen_",
            "gen_Demo",
            "gen_demo.yaml",
            "",
            None,
            5,
        ],
    )
    def test_non_generated_names(self, name: Any) -> None:
        assert dt.is_generated(name) is False


class TestTextsFor:
    @pytest.mark.parametrize(
        "name",
        [
            "hsls09_public",
            "els_2002",
            "did_els_hsls_panel",
            "assistments_0910",
        ],
    )
    def test_hand_written_ignores_registry(self, name: str) -> None:
        plain = dt.texts_for(name)
        assert plain == dt.DatasetTexts(kind="hand_written")
        assert plain.generated is False
        assert plain.quoted_name() is None

        given = registry(
            name=name,
            display_name="Some Survey",
            data_file="demo/data.sav",
            temporal_order=["start", "end"],
        )
        given["survey_design"]["cluster"] = {"available": True, "id_variable": "school_code"}
        assert dt.texts_for(name, given) == dt.DatasetTexts(kind="hand_written")

    def test_generated_full_record(self) -> None:
        content = registry(
            display_name="Demo Survey 2022",
            data_file="gen_demo/demo.sav",
            temporal_order=["start", "end"],
        )
        content["survey_design"]["cluster"] = {"available": True, "id_variable": "school_code"}
        texts = dt.texts_for("gen_demo", content)
        assert texts == dt.DatasetTexts(
            kind="generated",
            display_name="Demo Survey 2022",
            clusters="declared",
            cluster_id="school_code",
            waves=("start", "end"),
            file_kind="sav",
            sample_n=120,
        )
        assert texts.quoted_name() == '"Demo Survey 2022"'
        assert texts.generated is True

    def test_without_display_name(self) -> None:
        texts = dt.texts_for("gen_demo", registry())
        assert texts.display_name is None
        assert texts.quoted_name() is None

    def test_clusters_none_variants(self) -> None:
        for content in (
            registry(),
            with_cluster({"available": False}),
            registry(survey_design=None),
        ):
            texts = dt.texts_for("gen_demo", content)
            assert texts.clusters == "none"
            assert texts.cluster_id is None

    def test_waves_variants(self) -> None:
        assert dt.texts_for("gen_demo", registry(temporal_order=None)).waves == ()
        assert dt.texts_for("gen_demo", registry(temporal_order="start")).waves == ()
        assert dt.texts_for("gen_demo", registry(temporal_order={"first": 1})).waves == ()
        assert dt.texts_for("gen_demo", registry(temporal_order=["start", 2])).waves == (
            "start",
            "2",
        )

    @pytest.mark.parametrize(
        "data_file,expected",
        [
            ("gen_demo/demo.zsav", "zsav"),
            ("gen_demo/demo.SAV", "sav"),
            ("gen_demo/demo.csv", "csv"),
            ("gen_demo/demo.CSV", "csv"),
            ("gen_demo/demo.txt", None),
            (None, None),
        ],
    )
    def test_file_kind_variants(self, data_file: Any, expected: Any) -> None:
        assert dt.texts_for("gen_demo", registry(data_file=data_file)).file_kind == expected

    def test_texts_for_refusals(self) -> None:
        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for("gen_demo", None)
        assert str(caught.value) == (
            "Dataset 'gen_demo' is a run's own registry, and no registry was given for its texts."
        )

        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for("gen_demo", ["gen_demo"])  # type: ignore[arg-type]
        assert str(caught.value) == (
            "Dataset 'gen_demo' is a run's own registry, and no registry was given for its texts."
        )

        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for("gen_demo", registry(name="gen_other"))
        assert str(caught.value) == (
            "The registry given for the texts of 'gen_demo' is named 'gen_other'."
        )

        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for("gen_demo", registry(display_name="Bad_name"))
        assert str(caught.value) == (
            "The run registry given for the texts gives display_name 'Bad_name'; "
            "a display name is 1 to 80 characters of ASCII letters, digits, plain "
            "spaces and the marks : ( ) , . / ' -, begins with a letter or a digit, "
            "ends with a letter, a digit or one of ) . ', and holds no doubled - or '."
        )

        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for(
                "gen_demo",
                with_cluster({"available": False, "reconstructed_by": "rebuild_codes"}),
            )
        assert str(caught.value) == (
            "The run registry given for the texts gives survey_design.cluster.reconstructed_by; "
            "a run registry declares a cluster only by a column of its own file "
            "(available: true and its id_variable), and clusters rebuilt from other "
            "variables are not read for it."
        )

    def test_record_is_frozen(self) -> None:
        texts = dt.texts_for("hsls09_public")
        with pytest.raises(dataclasses.FrozenInstanceError):
            texts.display_name = "Changed"  # type: ignore[misc]


class TestActiveRegistry:
    def test_active_generated_registry_for_run_and_dataset(self, tmp_path: Path) -> None:
        content = registry(display_name="Demo Survey", data_file="gen_demo/demo.sav")
        content["survey_design"]["cluster"] = {"available": True, "id_variable": "school_code"}
        folder, record = run_folder(tmp_path, content)
        expected = dt.DatasetTexts(
            kind="generated",
            display_name="Demo Survey",
            clusters="declared",
            cluster_id="school_code",
            waves=("start", "end"),
            file_kind="sav",
            sample_n=120,
        )
        with rr.activated(folder, record):
            ctx = SimpleNamespace(
                dataset_name="gen_demo",
                output_dir=str(folder),
                run_registry=dict(record),
            )
            assert dt.texts_for_run(ctx) == expected
            assert dt.texts_for_dataset("gen_demo", output_dir=str(folder)) == expected
            assert dt.texts_for_dataset(None, output_dir=str(folder)) == expected

    def test_hand_written_name_refused_while_generated_active(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path)
        with rr.activated(folder, record):
            with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                dt.texts_for_dataset("els_2002")

    def test_texts_for_run_mismatched_dataset_name_refused(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path)
        with rr.activated(folder, record):
            ctx = SimpleNamespace(
                dataset_name="gen_other",
                output_dir=str(folder),
                run_registry=dict(record),
            )
            with pytest.raises(rr.RunRegistryError) as caught:
                dt.texts_for_run(ctx)
            assert str(caught.value) == (
                "The registry given for the texts of 'gen_other' is named 'gen_demo'."
            )

    def test_none_active_hand_written_and_generated(self, tmp_path: Path) -> None:
        ctx = SimpleNamespace(dataset_name="hsls09_public", output_dir=str(tmp_path))
        assert dt.texts_for_run(ctx) == dt.DatasetTexts(kind="hand_written")
        assert dt.texts_for_dataset("els_2002") == dt.DatasetTexts(kind="hand_written")
        with pytest.raises(rr.RunRegistryError) as caught:
            dt.texts_for_dataset("gen_demo")
        assert str(caught.value) == (
            "Dataset 'gen_demo' is a run's own registry, and no registry was given for its texts."
        )


class TestResolverImport:
    def test_dataset_texts_imports_resolver_under_one_name_only(self) -> None:
        text = (ROOT / "src/dataset_texts.py").read_text(encoding="utf-8")
        assert "from src import registry_resolver" in text
        flat = re.search(
            r"^\s*(import registry_resolver|from registry_resolver import|from src\.registry_resolver import)",
            text,
            re.M,
        )
        assert flat is None
