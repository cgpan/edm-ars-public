"""Batch 56a-2b: generated-run substitution for ITR display texts without a registry.

Covers dataset_texts.substitute_fixed, the five new table entries, display_plan
and _assembler_entry, display_text.citation_phrase / spec_for_writer, the
policy-values plot x_label on both fallback and repair paths, and the
policy-values sidecar subject rule. No model call, no network, no writes
outside tmp_path.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import assembler
from src import dataset_texts as dt
from src import display_text
from src import figure_contract as fc
from src import finalize
from src import plot_helpers
from src import registry_resolver as rr
from src.assembler import _display_citation_sentence
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parent.parent

HAND_WRITTEN_DATASETS: tuple[str, ...] = (
    "hsls09_public",
    "els_2002",
    "did_els_hsls_panel",
    "assistments_0910",
)
NON_GENERATED_NAMES: tuple[Any, ...] = (*HAND_WRITTEN_DATASETS, None)

NEW_SOURCES: tuple[str, ...] = (
    "display:itr_tab2_policy_values",
    "display:itr_tab3_subgroups",
    "display:itr_fig1_policy_values",
    "phrase:itr_tab2_policy_values",
    "figure-label:policy_values_plot",
)

#: Every locked spec of the ITR task, found by its task type, so the test names no file
#: (the builder's change: a file name built from pieces only worked around the leak test).
LOCKED_ITR_SPECS: tuple[str, ...] = tuple(
    path.name
    for path in sorted((ROOT / "runs" / "fixtures").glob("spec_*.json"))
    if json.loads(path.read_text(encoding="utf-8")).get("task_type") == "causal_itr"
)


def _source_text(source: str) -> str:
    if source.startswith("display:"):
        display_id = source.split(":", 1)[1]
        return str(fc.display_producer_registry()[display_id]["citation"])
    if source.startswith("phrase:"):
        display_id = source.split(":", 1)[1]
        return display_text.CITATION_BY_DISPLAY_ID[display_id]
    if source == "figure-label:policy_values_plot":
        return fc.POLICY_VALUES_X_LABEL
    raise KeyError(source)


def _load_locked_itr_spec(filename: str) -> dict[str, Any]:
    path = ROOT / "runs" / "fixtures" / filename
    return json.loads(path.read_text(encoding="utf-8"))


def _load_prompt_text(filename: str) -> str:
    path = ROOT / "agent_prompts" / filename
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and isinstance(data.get("system_prompt"), str)
    return data["system_prompt"]


def _generated_itr_spec(dataset_name: Any = "gen_demo") -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "task_type": "causal_itr",
        "required_displays": copy.deepcopy(fc.DEFAULT_DISPLAY_PLANS["itr"]["main"]),
    }


def _m7_results() -> dict[str, Any]:
    return {
        "analytic_n": 1200,
        "estimates": {
            "M7": {
                "policy_value": 0.72,
                "value_treat_all": 0.68,
                "value_treat_none": 0.55,
                "value_gain_vs_best_constant": 0.04,
                "gain_ci_lower": 0.01,
                "gain_ci_upper": 0.07,
                "n": 1200,
            },
        },
    }


def test_substitute_fixed_identity_for_hand_written_and_none() -> None:
    for dataset_name in NON_GENERATED_NAMES:
        for source in NEW_SOURCES:
            text = _source_text(source)
            assert dt.substitute_fixed(source, text, dataset_name) is text
    unknown_text = "unchanged text"
    assert dt.substitute_fixed("display:not_in_table", unknown_text, "gen_demo") is unknown_text


def test_substitute_fixed_replaces_all_five_sources_without_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rr.active_for_name("gen_demo") is None

    def _forbid_registry(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("substitute_fixed must not read a registry")

    monkeypatch.setattr(dt, "texts_for_dataset", _forbid_registry)
    for source in NEW_SOURCES:
        text = _source_text(source)
        entries = dt.GENERATED_RUN_SUBSTITUTIONS[source]
        assert len(entries) == 1
        _old, count, variants = entries[0]
        assert count == 1
        assert set(variants) == {"any"}
        expected = variants["any"]
        actual = dt.substitute_fixed(source, text, "gen_demo")
        assert actual == expected
        assert actual != text
        assert "college" not in actual.lower()


def test_substitute_fixed_refuses_cluster_variant_and_slot_sources() -> None:
    assert rr.active_for_name("gen_demo") is None
    for filename in (
        "writer_causal_soo.yaml",
        "analyst_causal_soo.yaml",
        "writer_psychometrics.yaml",
    ):
        source = "prompt:" + filename
        prompt_text = _load_prompt_text(filename)
        with pytest.raises(rr.RunRegistryError) as exc_info:
            dt.substitute_fixed(source, prompt_text, "gen_demo")
        message = str(exc_info.value)
        assert source in message
        assert "registry" in message.lower()
        assert "substitute" in message


def test_substitute_fixed_refuses_wrong_count() -> None:
    assert rr.active_for_name("gen_demo") is None
    for source in NEW_SOURCES:
        text = _source_text(source)
        with pytest.raises(rr.RunRegistryError) as zero_exc:
            dt.substitute_fixed(source, "unrelated display caption", "gen_demo")
        assert source in str(zero_exc.value)
        assert "0 times" in str(zero_exc.value)
        with pytest.raises(rr.RunRegistryError) as dup_exc:
            dt.substitute_fixed(source, text + " / " + text, "gen_demo")
        assert source in str(dup_exc.value)
        assert "2 times" in str(dup_exc.value)


def test_hand_written_runs_keep_locked_itr_display_plan_and_writer_spec() -> None:
    for filename in LOCKED_ITR_SPECS:
        baseline = _load_locked_itr_spec(filename)
        baseline_plan = fc.display_plan(baseline)
        baseline_writer = display_text.spec_for_writer(baseline)
        assert baseline_writer["required_displays"] == [
            display_text.display_entry_for_writer(entry)
            for entry in baseline["required_displays"]
            if isinstance(entry, dict)
        ]
        for key, value in baseline.items():
            if key != "required_displays":
                assert baseline_writer[key] == value

        for dataset_name in NON_GENERATED_NAMES:
            variant = copy.deepcopy(baseline)
            variant["dataset"] = dataset_name
            assert fc.display_plan(variant)["entries"] == baseline_plan["entries"]
            assert (
                display_text.spec_for_writer(variant)["required_displays"]
                == baseline_writer["required_displays"]
            )

        no_dataset = copy.deepcopy(baseline)
        no_dataset.pop("dataset", None)
        assert fc.display_plan(no_dataset)["entries"] == baseline_plan["entries"]
        assert (
            display_text.spec_for_writer(no_dataset)["required_displays"]
            == baseline_writer["required_displays"]
        )

    assert isinstance(fc.display_plan(None)["entries"], dict)
    assert display_text.spec_for_writer(None) == {}


def test_hand_written_runs_keep_citation_phrase_and_plot_kwargs() -> None:
    registry = fc.display_producer_registry()
    for dataset_name in NON_GENERATED_NAMES:
        for display_id, phrase in display_text.CITATION_BY_DISPLAY_ID.items():
            assert display_text.citation_phrase({"id": display_id}, dataset_name) == phrase

        kwargs: dict[str, Any] = {
            "x_label": fc.POLICY_VALUES_X_LABEL,
            "title": "Policy Values",
        }
        updated = fc._kwargs_for_run("policy_values_plot", kwargs, dataset_name)
        assert updated is kwargs
        assert updated["x_label"] is fc.POLICY_VALUES_X_LABEL

        # A plan entry's citation is its id's phrase, else the registry's citation (the
        # builder's correction: the phrase wins wherever the phrase table knows the id).
        plan = fc.display_plan(_generated_itr_spec(dataset_name))
        for display_id, entry in plan["entries"].items():
            expected = (
                display_text.CITATION_BY_DISPLAY_ID.get(display_id)
                or registry[display_id]["citation"]
            )
            assert entry["citation"] == expected


def test_the_registry_citation_path_substitutes_for_a_generated_run() -> None:
    # The builder's: an entry with no citation of its own takes the registry's.
    registry = fc.display_producer_registry()
    bare = {"id": "itr_tab2_policy_values", "kind": "table"}
    neutral = dt.GENERATED_RUN_SUBSTITUTIONS["display:itr_tab2_policy_values"][0][2]["any"]
    assert fc._assembler_entry(bare, dataset_name="gen_demo")["citation"] == neutral
    for dataset_name in NON_GENERATED_NAMES:
        assert (
            fc._assembler_entry(bare, dataset_name=dataset_name)["citation"]
            == registry["itr_tab2_policy_values"]["citation"]
        )


def test_display_plan_hands_the_dataset_to_the_registry_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The builder's: every ITR plan entry carries its phrase (the default plan sets it
    # at import), so the registry path is reached only for an id with no phrase. That
    # display_plan hands the spec's dataset on is therefore shown on the call itself.
    seen: list[Any] = []
    real = fc._assembler_entry

    def recording(entry: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs.get("dataset_name"))
        return real(entry, **kwargs)

    monkeypatch.setattr(fc, "_assembler_entry", recording)
    fc.display_plan(_generated_itr_spec("gen_demo"))
    assert seen and all(value == "gen_demo" for value in seen)
    seen.clear()
    fc.display_plan(_generated_itr_spec("hsls09_public"))
    assert seen and all(value == "hsls09_public" for value in seen)


def test_display_plan_hands_the_dataset_to_the_appendix_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The review's S2: the appendix call is the one without a title.
    calls: list[tuple[Any, bool]] = []
    real = fc._assembler_entry

    def recording(entry: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append((kwargs.get("dataset_name"), "title" in kwargs))
        return real(entry, **kwargs)

    monkeypatch.setattr(fc, "_assembler_entry", recording)
    spec = {
        "dataset": "gen_demo",
        "task_type": "causal_itr",
        "required_displays": [
            {"id": "itr_tab1_sample", "kind": "table", "required": True, "main_text": True},
            {"id": "itr_tab3_subgroups", "kind": "table", "required": False, "main_text": False},
        ],
    }
    plan = fc.display_plan(spec)
    assert plan["appendix"]
    appendix_calls = [dataset for dataset, has_title in calls if not has_title]
    assert appendix_calls and all(dataset == "gen_demo" for dataset in appendix_calls)


def test_the_locked_itr_specs_are_found_by_their_task_type() -> None:
    assert len(LOCKED_ITR_SPECS) >= 3
    for filename in LOCKED_ITR_SPECS:
        assert _load_locked_itr_spec(filename)["task_type"] == "causal_itr"


def test_a_generated_spec_whose_entries_hold_only_ids_gets_neutral_words() -> None:
    # The builder's: the entries take over the HSLS phrase from the default plan.
    assert rr.active_for_name("gen_demo") is None
    spec = {
        "dataset": "gen_demo",
        "task_type": "causal_itr",
        "required_displays": [
            {"id": entry["id"], "kind": entry["kind"]}
            for entry in fc.DEFAULT_DISPLAY_PLANS["itr"]["main"]
        ],
    }
    plan = fc.display_plan(spec)
    neutral = dt.GENERATED_RUN_SUBSTITUTIONS["phrase:itr_tab2_policy_values"][0][2]["any"]
    assert plan["entries"]["itr_tab2_policy_values"]["citation"] == neutral
    for entry in plan["entries"].values():
        assert "college" not in entry["citation"].lower()
        assert "college" not in _display_citation_sentence(entry).lower()
    writer = display_text.spec_for_writer(spec)
    by_id = {entry["id"]: entry for entry in writer["required_displays"]}
    assert by_id["itr_tab2_policy_values"]["citation"] == neutral
    for entry in writer["required_displays"]:
        assert "college" not in entry["citation"].lower()


def test_a_generated_run_changes_neither_the_default_plan_nor_the_spec() -> None:
    hsls_phrase = display_text.CITATION_BY_DISPLAY_ID["itr_tab2_policy_values"]
    spec = _generated_itr_spec("gen_demo")
    before = copy.deepcopy(spec)
    fc.display_plan(spec)
    display_text.spec_for_writer(spec)
    assert spec == before
    default = {entry["id"]: entry for entry in fc.DEFAULT_DISPLAY_PLANS["itr"]["main"]}
    assert default["itr_tab2_policy_values"]["citation"] == hsls_phrase


def test_an_explicit_citation_equal_to_its_phrase_is_substituted_only_for_a_generated_run() -> None:
    hsls_phrase = display_text.CITATION_BY_DISPLAY_ID["itr_tab2_policy_values"]
    neutral = dt.GENERATED_RUN_SUBSTITUTIONS["phrase:itr_tab2_policy_values"][0][2]["any"]
    carried = {"id": "itr_tab2_policy_values", "kind": "table", "citation": hsls_phrase}
    assert display_text.citation_phrase(carried, "gen_demo") == neutral
    for dataset_name in NON_GENERATED_NAMES:
        assert display_text.citation_phrase(carried, dataset_name) == hsls_phrase
    other = {"id": "itr_tab2_policy_values", "kind": "table", "citation": "the table's own words"}
    assert display_text.citation_phrase(other, "gen_demo") == "the table's own words"


def test_generated_itr_spec_has_no_college_in_plan_writer_or_assembler() -> None:
    assert rr.active_for_name("gen_demo") is None
    spec = _generated_itr_spec("gen_demo")
    plan = fc.display_plan(spec)
    assert set(plan["required"]) == {
        entry["id"] for entry in fc.DEFAULT_DISPLAY_PLANS["itr"]["main"]
    }
    for entry in plan["entries"].values():
        assert entry["citation"]
        assert "college" not in entry["citation"].lower()
        sentence = _display_citation_sentence(entry)
        assert "college" not in sentence.lower()

    # The builder's correction: a plan entry's citation is its id's phrase, which wins
    # over the registry's citation wherever the phrase table knows the id.
    assert (
        plan["entries"]["itr_tab2_policy_values"]["citation"]
        == "the estimated policy value under each assignment rule and the value gain"
    )
    assert (
        plan["entries"]["itr_tab3_subgroups"]["citation"]
        == "the estimated policy value in each subgroup"
    )
    assert (
        plan["entries"]["itr_fig1_policy_values"]["citation"]
        == "the estimated policy values"
    )

    writer_spec = display_text.spec_for_writer(spec)
    assert len(writer_spec["required_displays"]) == len(spec["required_displays"])
    by_id = {entry["id"]: entry for entry in writer_spec["required_displays"]}
    for display in writer_spec["required_displays"]:
        assert display["citation"]
        assert "college" not in display["citation"].lower()
    expected_phrase = (
        "the estimated policy value under each assignment rule and the value gain"
    )
    assert by_id["itr_tab2_policy_values"]["citation"] == expected_phrase
    assert (
        display_text.citation_phrase({"id": "itr_tab2_policy_values"}, "gen_demo")
        == expected_phrase
    )

    # An explicit spec citation wins unchanged even for a generated dataset.
    custom = {
        "id": "itr_tab2_policy_values",
        "kind": "table",
        "title": "Policy Values",
        "citation": "the custom explicit citation",
    }
    assert fc._assembler_entry(custom, dataset_name="gen_demo")["citation"] == (
        "the custom explicit citation"
    )
    assert display_text.citation_phrase(custom, "gen_demo") == (
        "the custom explicit citation"
    )

    # Appendix displays in display_plan also receive dataset_name.
    appendix_spec = {
        "dataset": "gen_demo",
        "task_type": "causal_itr",
        "required_displays": [
            {
                "id": "itr_tab1_sample",
                "kind": "table",
                "family": "itr",
                "title": "Sample and Evaluation Split",
                "required": True,
                "main_text": True,
            },
            {
                "id": "itr_tab3_subgroups",
                "kind": "table",
                "family": "itr",
                "title": "Subgroup Policy Values",
                "required": False,
                "main_text": False,
            },
        ],
    }
    appendix_plan = fc.display_plan(appendix_spec)
    assert appendix_plan["appendix"]
    assert (
        appendix_plan["entries"]["itr_tab3_subgroups"]["citation"]
        == "the estimated policy value in each subgroup"
    )
    assert "college" not in appendix_plan["appendix"][0]["citation"].lower()


def test_generated_itr_fallback_plot_x_label_has_no_college(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rr.active_for_name("gen_demo") is None
    captured: list[dict[str, Any]] = []

    def _recording_policy_values_plot(*_args: Any, **kwargs: Any) -> None:
        captured.append(dict(kwargs))

    monkeypatch.setattr(plot_helpers, "policy_values_plot", _recording_policy_values_plot)

    gen_dir = tmp_path / "gen_run"
    gen_dir.mkdir()
    outcomes = {
        outcome["id"]: outcome
        for outcome in fc.generate_missing_displays(
            _generated_itr_spec("gen_demo"),
            _m7_results(),
            str(gen_dir),
        )
    }
    assert outcomes["itr_fig1_policy_values"]["generated"] is True
    assert len(captured) == 1
    assert captured[0]["x_label"] == "Estimated policy value (mean outcome)"
    assert "college" not in captured[0]["x_label"].lower()
    assert not (gen_dir / "itr_fig1_policy_values.pdf").exists()

    captured.clear()
    hw_dir = tmp_path / "hand_written_run"
    hw_dir.mkdir()
    hw_outcomes = {
        outcome["id"]: outcome
        for outcome in fc.generate_missing_displays(
            _generated_itr_spec("hsls09_public"),
            _m7_results(),
            str(hw_dir),
        )
    }
    assert hw_outcomes["itr_fig1_policy_values"]["generated"] is True
    assert len(captured) == 1
    assert captured[0]["x_label"] == fc.POLICY_VALUES_X_LABEL


def test_generated_itr_repair_path_substitutes_x_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rr.active_for_name("gen_demo") is None
    captured: list[dict[str, Any]] = []

    def _recording_policy_values_plot(*_args: Any, **kwargs: Any) -> None:
        captured.append(dict(kwargs))

    monkeypatch.setattr(plot_helpers, "policy_values_plot", _recording_policy_values_plot)
    monkeypatch.setattr(
        fc,
        "_policy_values_disagreement",
        lambda *_args, **_kwargs: "recorded policy values disagree with M7",
    )

    def _write_recorded_policy_figure(folder: Path) -> None:
        folder.mkdir()
        (folder / "itr_fig1_policy_values.pdf").write_bytes(b"%PDF-1.4 recorded\n")
        sidecar = {
            "id": "itr_fig1_policy_values",
            "kind": "policy_values",
            "recorded": True,
            "apa_title": "Estimated Policy Values With Confidence Intervals",
        }
        (folder / "fig_itr_fig1_policy_values.json").write_text(
            json.dumps(sidecar),
            encoding="utf-8",
        )

    gen_dir = tmp_path / "gen_repair"
    _write_recorded_policy_figure(gen_dir)
    gen_outcomes = {
        outcome["id"]: outcome
        for outcome in fc.generate_missing_displays(
            _generated_itr_spec("gen_demo"),
            _m7_results(),
            str(gen_dir),
        )
    }
    assert gen_outcomes["itr_fig1_policy_values"]["generated"] is True
    assert "disagree" in gen_outcomes["itr_fig1_policy_values"]["reason"]
    assert len(captured) == 1
    assert captured[0]["x_label"] == "Estimated policy value (mean outcome)"
    assert "college" not in captured[0]["x_label"].lower()

    captured.clear()
    hw_dir = tmp_path / "hw_repair"
    _write_recorded_policy_figure(hw_dir)
    hw_outcomes = {
        outcome["id"]: outcome
        for outcome in fc.generate_missing_displays(
            _generated_itr_spec("hsls09_public"),
            _m7_results(),
            str(hw_dir),
        )
    }
    assert hw_outcomes["itr_fig1_policy_values"]["generated"] is True
    assert len(captured) == 1
    assert captured[0]["x_label"] == fc.POLICY_VALUES_X_LABEL

    captured.clear()
    direct_dir = tmp_path / "direct_repair"
    _write_recorded_policy_figure(direct_dir)
    fig_entry = next(
        copy.deepcopy(entry)
        for entry in fc.DEFAULT_DISPLAY_PLANS["itr"]["main"]
        if entry["id"] == "itr_fig1_policy_values"
    )
    reason = fc._repair_recorded_figure(
        fig_entry,
        _m7_results(),
        {},
        {},
        "itr",
        str(direct_dir),
    )
    assert reason == "recorded policy values disagree with M7"
    assert len(captured) == 1
    assert captured[0]["x_label"] == fc.POLICY_VALUES_X_LABEL


def test_citation_subject_from_sidecar_requires_both_attendance_and_college() -> None:
    assert (
        fc._citation_subject_from_sidecar(
            {
                "kind": "policy_values",
                "title": "Estimated School Attendance by Assignment Rule",
            }
        )
        == "estimated policy values with confidence intervals"
    )
    assert (
        fc._citation_subject_from_sidecar(
            {
                "kind": "policy_values",
                "title": "Estimated College-Attendance Probabilities by Assignment Rule",
            }
        )
        == "the estimated college-attendance probabilities by assignment rule"
    )
    assert (
        fc._citation_subject_from_sidecar(
            {
                "kind": "policy_values",
                "title": "Estimated College Enrollment by Assignment Rule",
            }
        )
        == "estimated policy values with confidence intervals"
    )
    assert (
        fc._citation_subject_from_sidecar(
            {
                "kind": "policy_values",
                "title": "Estimated Policy Values With Confidence Intervals",
            }
        )
        == "estimated policy values with confidence intervals"
    )


# --- the builder's tests after the fresh review (M1, M2, S1) ------------------------------

TEMPLATE = """\\documentclass[man,floatsintext]{apa7}
\\title{%%PLACEHOLDER:TITLE%%}
\\shorttitle{%%PLACEHOLDER:SHORTTITLE%%}
\\authorsnames{%%PLACEHOLDER:AUTHORS%%}
\\abstract{%%PLACEHOLDER:ABSTRACT%%}
\\keywords{%%PLACEHOLDER:KEYWORDS%%}
\\input{numbers}
\\begin{document}
\\maketitle
%%PLACEHOLDER:PAPER_BODY%%
\\printbibliography
\\end{document}
"""
FRONT = (
    "\\title{A treatment rule for a generated dataset}\n"
    "\\begin{abstract}Question. Data and sample. Design. Estimate. Scope.\\end{abstract}\n"
    "\\keywords{policy learning, treatment rules}"
)


def _stand_in_orchestrator(dataset_name: Any) -> tuple[Orchestrator, list[str]]:
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.ctx = SimpleNamespace(dataset_name=dataset_name, locked_research_spec=None)
    logged: list[str] = []
    orchestrator._log = lambda _agent, message: logged.append(message)  # type: ignore[method-assign]
    return orchestrator, logged


def test_a_generated_runs_research_spec_carries_its_dataset() -> None:
    # The review's M1: missing, another dataset, or None all become the run's own.
    for written in ({}, {"dataset": "hsls09_public"}, {"dataset": None}):
        orchestrator, logged = _stand_in_orchestrator("gen_demo")
        spec = dict(written, task_type="causal_itr")
        assert orchestrator._carry_locked_guidance(spec)["dataset"] == "gen_demo"
        assert len(logged) == 1 and "gen_demo" in logged[0]
    orchestrator, logged = _stand_in_orchestrator("gen_demo")
    assert orchestrator._carry_locked_guidance({"dataset": "gen_demo"}) == {"dataset": "gen_demo"}
    assert logged == []


def test_a_hand_written_runs_research_spec_is_as_written() -> None:
    for dataset_name in NON_GENERATED_NAMES:
        for written in ({"task_type": "causal_itr"}, {"task_type": "causal_itr", "dataset": "els_2002"}):
            orchestrator, logged = _stand_in_orchestrator(dataset_name)
            spec = dict(written)
            assert orchestrator._carry_locked_guidance(spec) == written
            assert logged == []


def _write_policy_table(folder: Path) -> None:
    (folder / "tables").mkdir()
    (folder / "tables" / "itr_tab2_policy_values.tex").write_text(
        "\\begin{table}[htbp]\n\\caption{Policy values and value gain.}\n"
        "\\label{tab:itr_tab2_policy_values}\n\\begin{tabular}{lr}\n\\toprule\n"
        "Rule & Value \\\\\n\\midrule\nLearned & 0.72 \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )


def _assembled(folder: Path, dataset_name: Any) -> str:
    tex, _report = assembler.assemble_manuscript(
        template=TEMPLATE,
        front=FRONT,
        sections=[{"name": "Results", "body": "The rules are compared below."}],
        results={"figures_metadata": []},
        output_dir=str(folder),
        required_displays=["itr_tab2_policy_values"],
        dataset_name=dataset_name,
    )
    return tex


def test_the_table_sentence_has_the_runs_words_for_a_generated_run(tmp_path: Path) -> None:
    # The review's M2: through assemble_manuscript, as the paper is built.
    hsls_phrase = display_text.CITATION_BY_DISPLAY_ID["itr_tab2_policy_values"]
    neutral = dt.GENERATED_RUN_SUBSTITUTIONS["phrase:itr_tab2_policy_values"][0][2]["any"]
    folder = tmp_path / "generated"
    folder.mkdir()
    _write_policy_table(folder)
    tex = _assembled(folder, "gen_demo")
    assert neutral in tex
    assert "college" not in tex.lower()
    for dataset_name in NON_GENERATED_NAMES:
        folder = tmp_path / ("hand_" + str(dataset_name))
        folder.mkdir()
        _write_policy_table(folder)
        tex = _assembled(folder, dataset_name)
        assert hsls_phrase in tex
        assert neutral not in tex


def test_reassemble_paper_hands_the_dataset_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def recording(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen.update(kwargs)
        return "", {}

    monkeypatch.setattr(assembler, "assemble_manuscript", recording)
    paper_tex = TEMPLATE.replace("%%PLACEHOLDER:PAPER_BODY%%", "\\section{Results}\nText.")
    assembler.reassemble_paper(
        template=TEMPLATE, paper_tex=paper_tex, results={}, output_dir=str(tmp_path),
        dataset_name="gen_demo",
    )
    assert seen.get("dataset_name") == "gen_demo"


@pytest.mark.parametrize("dataset_name", ["gen_demo", "hsls09_public"])
def test_finalize_hands_the_specs_dataset_to_the_assembler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_name: str
) -> None:
    seen: dict[str, Any] = {}

    class Reached(Exception):
        pass

    def recording(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen.update(kwargs)
        raise Reached

    monkeypatch.setattr(assembler, "reassemble_paper", recording)
    monkeypatch.setattr(
        finalize, "_run_restricted_subset", lambda _ctx, _config, _out, tex, _log: (tex, {}, [])
    )
    monkeypatch.setattr(fc, "generate_missing_displays", lambda _spec, _results, _out: [])
    (tmp_path / "paper.tex").write_text(
        TEMPLATE.replace("%%PLACEHOLDER:PAPER_BODY%%", "\\section{Results}\nText."), encoding="utf-8"
    )
    (tmp_path / "research_spec.json").write_text(
        json.dumps({"dataset": dataset_name, "task_type": "causal_itr"}), encoding="utf-8"
    )
    config = {"verification": {"assembler": {"enabled": True}}}
    outcome = finalize._run_assembler(
        SimpleNamespace(research_spec=None), config, str(tmp_path), {}, lambda *_args: None
    )
    assert outcome.get("ran") is False and "Reached" in str(outcome.get("error"))
    assert seen.get("dataset_name") == dataset_name


def test_substitute_fixed_refuses_every_source_that_is_not_a_display_text() -> None:
    # The review's S1: not even an existing source whose entries are all "any".
    for source in ("template:conference", "prompt:writer_psychometrics.yaml", "skill:causal-estimand-definition"):
        assert source in dt.GENERATED_RUN_SUBSTITUTIONS
        for dataset_name in ("gen_demo", *NON_GENERATED_NAMES):
            with pytest.raises(rr.RunRegistryError) as caught:
                dt.substitute_fixed(source, "text", dataset_name)
            assert source in str(caught.value) and "substitute" in str(caught.value)


def test_substitute_fixed_refuses_a_display_source_with_a_cluster_variant_or_a_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The builder's, after the refusal of other kinds: the variant and slot checks are
    # reached only by a display source, so the table is given two such sources here.
    table = dict(dt.GENERATED_RUN_SUBSTITUTIONS)
    table["display:test_cluster_words"] = (
        ("the old words", 1, {"declared": "the clustered words", "none": "the plain words"}),
    )
    table["display:test_slot_words"] = (("the old words", 1, {"any": "the words of {dataset}"}),)
    monkeypatch.setattr(dt, "GENERATED_RUN_SUBSTITUTIONS", table)
    for source in ("display:test_cluster_words", "display:test_slot_words"):
        with pytest.raises(rr.RunRegistryError) as caught:
            dt.substitute_fixed(source, "the old words", "gen_demo")
        assert source in str(caught.value) and "substitute" in str(caught.value)
        assert dt.substitute_fixed(source, "the old words", "hsls09_public") == "the old words"
