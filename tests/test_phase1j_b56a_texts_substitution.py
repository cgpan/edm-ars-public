"""Batch 56a-1 (call 2): skill reference gate, generated-run text substitution,
and Problem Formulator locked-spec sentence.

Synthetic registries only, named ``gen_...``, with neutral lower-case variable
names, in temporary folders. No model call, no network, no writes outside
``tmp_path``.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from src import dataset_texts as dt
from src import display_text
from src import figure_contract
from src import registry_resolver as rr
from src.agents.base import BaseAgent, load_prompt
from src.agents.problem_formulator import ProblemFormulator
from src.agents.writer import Writer
from src.config import load_config
from src.context import PipelineContext
from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
from src.orchestrator import Orchestrator, _resolve_skill_caps
from src.skills import Skill, SkillRegistry, load_skills_from_directory, resolve_references
from src.task_template import _TASK_REGISTRY

ROOT = Path(__file__).resolve().parent.parent

HAND_WRITTEN_DATASETS: tuple[str, ...] = (
    "hsls09_public",
    "els_2002",
    "did_els_hsls_panel",
    "assistments_0910",
)

#: The non-pointer matches remaining after batch 56b-2: every real dataset-skill
#: pointer has been replaced for generated runs. (source, phrase, count, note).
POINTERS_LEFT = (
    ("prompt:verifier.yaml", "D1", 2, "not a pointer: the Verifier's dimension D1"),
    ("skill:prediction-critic-checklist", "school-aware-train-test-split", 1,
     "not a pointer: the source provenance note"),
)

#: (dataset, task type, stage) -> the composed skills the gate leaves out, in their order
#: (context "", the orchestrator's caps); every other combination loses none.
GATE_LOSSES = {
    ('assistments_0910', 'causal_itr', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('assistments_0910', 'causal_itr', 'Critic'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('assistments_0910', 'causal_itr', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('assistments_0910', 'causal_soo', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('assistments_0910', 'causal_soo', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('assistments_0910', 'prediction', 'Analyst'): ('clustered-bootstrap-ci-and-icc',),
    ('assistments_0910', 'prediction', 'Critic'): ('survey-weights-brr-replicate', 'clustered-bootstrap-ci-and-icc'),
    ('assistments_0910', 'prediction', 'Writer'): ('survey-weights-brr-replicate', 'clustered-bootstrap-ci-and-icc', 'hsls09-multilevel-limitations-paragraph', 'hsls09-survey-weights-limitations-paragraph'),
    ('did_els_hsls_panel', 'causal_itr', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('did_els_hsls_panel', 'causal_itr', 'Critic'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('did_els_hsls_panel', 'causal_itr', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('did_els_hsls_panel', 'causal_soo', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('did_els_hsls_panel', 'causal_soo', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('did_els_hsls_panel', 'prediction', 'Analyst'): ('clustered-bootstrap-ci-and-icc',),
    ('did_els_hsls_panel', 'prediction', 'Critic'): ('survey-weights-brr-replicate', 'clustered-bootstrap-ci-and-icc'),
    ('did_els_hsls_panel', 'prediction', 'Writer'): ('survey-weights-brr-replicate', 'clustered-bootstrap-ci-and-icc', 'hsls09-multilevel-limitations-paragraph', 'hsls09-survey-weights-limitations-paragraph'),
    ('els_2002', 'causal_itr', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('els_2002', 'causal_itr', 'Critic'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('els_2002', 'causal_itr', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('els_2002', 'causal_soo', 'Analyst'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('els_2002', 'causal_soo', 'DataEngineer'): ('hsls09-causal-conventions', 'cluster-id-reconstruction-from-fingerprints'),
    ('els_2002', 'prediction', 'Critic'): ('survey-weights-brr-replicate',),
    ('els_2002', 'prediction', 'Writer'): ('survey-weights-brr-replicate', 'hsls09-multilevel-limitations-paragraph', 'hsls09-survey-weights-limitations-paragraph'),
}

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

PRESENT_PF_SENTENCE = (
    "Apply the methodology skills (G1 DAG, G2 estimand definition, "
    "hsls09-causal-conventions) to the locked treatment, outcome, "
    "adjustment set, and method battery."
)

GENERATED_PF_SENTENCE = (
    "Apply the methodology skills (G1 DAG, G2 estimand definition) "
    "to the locked treatment, outcome, adjustment set, and method battery."
)


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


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


def run_folder(
    tmp_path: Path,
    content: Any = None,
    *,
    sub: str = "run",
) -> tuple[Path, dict[str, str]]:
    folder = tmp_path / sub
    folder.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_dump(
        registry() if content is None else content,
        sort_keys=False,
    ).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    return folder, {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(data).hexdigest(),
        "source": "given.yaml",
    }


def _load_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for path in sorted((ROOT / "agent_prompts").glob("*.yaml")):
        if ".v1." in path.name:
            continue
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict) and isinstance(data.get("system_prompt"), str), (
            path.name
        )
        sources["prompt:" + path.name] = data["system_prompt"]
    for skill in load_skills_from_directory(ROOT / "skills"):
        if not skill.applicable_datasets:
            sources["skill:" + skill.name] = skill.body
    sources["template:conference"] = (
        ROOT / "templates" / "paper_template_v2.tex"
    ).read_text(encoding="utf-8")
    for display_id, entry in sorted(figure_contract.display_producer_registry().items()):
        citation = entry.get("citation")
        if isinstance(citation, str) and citation:
            sources["display:" + display_id] = citation
    for display_id, phrase in sorted(display_text.CITATION_BY_DISPLAY_ID.items()):
        sources["phrase:" + display_id] = phrase
    sources["figure-label:policy_values_plot"] = figure_contract.POLICY_VALUES_X_LABEL
    for path in sorted((ROOT / "data_registry" / "task_templates").glob("*.yaml")):
        sources["task-template:" + path.name] = path.read_text(encoding="utf-8")
    for path in sorted((ROOT / "data_registry" / "evaluation_rubrics").glob("*.yaml")):
        sources["rubric:" + path.name] = path.read_text(encoding="utf-8")
    return sources


@pytest.fixture(scope="module")
def all_sources() -> dict[str, str]:
    return _load_sources()


@pytest.fixture(scope="module")
def loaded_skills() -> list[Skill]:
    return load_skills_from_directory(ROOT / "skills")


def _task_types() -> tuple[str, ...]:
    names = tuple(sorted(_TASK_REGISTRY.keys()))
    assert len(names) == 5, f"expected five registered task types, got {names}"
    return names


def _split_prompt_stem(stem: str, task_types: tuple[str, ...]) -> tuple[str, str | None]:
    for task_type in sorted(task_types, key=len, reverse=True):
        suffix = "_" + task_type
        if stem.endswith(suffix):
            return stem[: -len(suffix)], task_type
    return stem, None


def _make_skill(
    name: str,
    *,
    applicable_datasets: list[str] | None = None,
    references_skills: list[str] | None = None,
    body: str = "Body.",
) -> Skill:
    return Skill(
        name=name,
        layer="methodology",
        description=f"Synthetic skill {name}.",
        body=body,
        applicable_datasets=list(applicable_datasets or []),
        references_skills=list(references_skills or []),
    )


def _agents_by_key(orch: Any) -> dict[str, BaseAgent]:
    found: dict[str, BaseAgent] = {}

    def record(obj: Any) -> None:
        if isinstance(obj, BaseAgent):
            key = obj.agent_name.lower().replace(" ", "_")
            found[key] = obj

    for value in vars(orch).values():
        record(value)
        if isinstance(value, dict):
            for item in value.values():
                record(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                record(item)
    return found


class TestTable:
    def test_every_table_source_is_a_known_source(self, all_sources: dict[str, str]) -> None:
        unknown = set(dt.GENERATED_RUN_SUBSTITUTIONS) - set(all_sources)
        assert not unknown, f"table references unknown sources: {sorted(unknown)}"

    def test_every_old_occurs_count_times_without_overlap(
        self, all_sources: dict[str, str]
    ) -> None:
        for source, entries in dt.GENERATED_RUN_SUBSTITUTIONS.items():
            text = all_sources[source]
            all_spans: list[tuple[int, int, int]] = []
            for idx, (old, count, _variants) in enumerate(entries):
                assert isinstance(old, str) and old != "", (source, idx)
                assert isinstance(count, int) and count >= 1, (source, idx)
                assert text.count(old) == count, (
                    f"{source}[{idx}]: expected {count} occurrences, found {text.count(old)}"
                )
                spans = [m.span() for m in re.finditer(re.escape(old), text)]
                assert len(spans) == count, (source, idx)
                for start, end in spans:
                    all_spans.append((start, end, idx))
            all_spans.sort()
            for (prev_start, prev_end, prev_idx), (curr_start, curr_end, curr_idx) in zip(
                all_spans, all_spans[1:]
            ):
                assert prev_end <= curr_start, (
                    f"{source}: entries {prev_idx} ({prev_start}, {prev_end}) and "
                    f"{curr_idx} ({curr_start}, {curr_end}) overlap"
                )

    def test_variants_shape_and_slots(self) -> None:
        slot_re = re.compile(r"\{[^{}]*\}")
        common_slots = {"{dataset}", "{sample_n}", "{waves}"}
        declared_slots = common_slots | {"{cluster_id}"}
        for source, entries in dt.GENERATED_RUN_SUBSTITUTIONS.items():
            for idx, (_old, _count, variants) in enumerate(entries):
                keys = set(variants)
                assert keys in ({"any"}, {"declared", "none"}, {"none"}), (
                    source,
                    idx,
                    keys,
                )
                for key, value in variants.items():
                    assert isinstance(value, str), (source, idx, key)
                    slots = set(slot_re.findall(value))
                    allowed = declared_slots if key == "declared" else common_slots
                    assert slots <= allowed, (source, idx, key, slots)
                    stripped = value
                    for slot in allowed:
                        stripped = stripped.replace(slot, "")
                    assert "{" not in stripped and "}" not in stripped, (
                        source,
                        idx,
                        key,
                    )

    def test_56a_2a_table_placement(self) -> None:
        # 56a-2a's five new sources follow 56a-1's 19, in this order. A source that a
        # later batch appends at the end moves none of them.
        keys = list(dt.GENERATED_RUN_SUBSTITUTIONS)
        first = keys.index("template:conference")
        assert first == 19
        assert keys[first:first + 5] == [
            "template:conference",
            "prompt:writer_causal_soo.yaml",
            "prompt:writer_causal_itr.yaml",
            "prompt:writer_psychometrics.yaml",
            "skill:paper-section-content-prediction",
        ]
        # The estimand skill: 56a-1's entry first, then 56a-2a's six, in order. A later
        # entry appended at the end does not move them.
        entries = dt.GENERATED_RUN_SUBSTITUTIONS["skill:causal-estimand-definition"]
        expected_prefixes = (
            "| **Super-population** |",
            "**ATT example:**",
            "| **Analytic sample** |",
            "| **Sampling-frame population** |",
            '- "**in the analytic sample**"',
            "If V3.x or later wants population-marginal estimands, they need survey",
            '"The effect of the treatment variable" is not a sentence',
        )
        assert len(entries) >= len(expected_prefixes)
        for entry, prefix in zip(entries, expected_prefixes):
            assert entry[2]["any"].startswith(prefix), (prefix, entry[2]["any"])
        # The two causal Writer prompts: the Data line, the standard-error line, then the
        # Results line's interval and the Limitations line (the review's M2).
        for source in ("prompt:writer_causal_soo.yaml", "prompt:writer_causal_itr.yaml"):
            olds = [entry[0] for entry in dt.GENERATED_RUN_SUBSTITUTIONS[source]]
            assert len(olds) >= 4, source
            assert "Standard-error strategy" in olds[1], source
            assert olds[2] == "     (per G2 INT-01) + 95% CI cluster-robust.", source
            assert "clustered SE only" in olds[3], source


class TestPointersLeft:
    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_pointers_left_exact(
        self,
        tmp_path: Path,
        all_sources: dict[str, str],
        loaded_skills: list[Skill],
        cluster_spec: dict[str, Any] | None,
    ) -> None:
        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)

        expected = {
            (source, phrase): count
            for source, phrase, count, _part in POINTERS_LEFT
        }
        assert len(expected) == len(POINTERS_LEFT)

        dataset_skill_names = sorted(
            {skill.name for skill in loaded_skills if skill.applicable_datasets}
        )
        phrases = ["D1", *dataset_skill_names]
        patterns = [(phrase, re.compile(rf"\b{re.escape(phrase)}\b")) for phrase in phrases]

        actual: dict[tuple[str, str], int] = {}
        with rr.activated(folder, record):
            for source, text in all_sources.items():
                substituted = dt.substitute(source, text, "gen_demo")
                for phrase, pattern in patterns:
                    hits = len(pattern.findall(substituted))
                    if hits:
                        actual[(source, phrase)] = hits

        assert actual == expected


class TestSubstitute:
    def test_hand_written_and_none_return_same_object(
        self, all_sources: dict[str, str]
    ) -> None:
        for dataset_name in (*HAND_WRITTEN_DATASETS, None):
            for source, text in all_sources.items():
                result = dt.substitute(source, text, dataset_name)
                assert result is text, (dataset_name, source)

    def test_generated_unlisted_source_returns_same_object(
        self, tmp_path: Path, all_sources: dict[str, str]
    ) -> None:
        unlisted = [
            (source, text)
            for source, text in all_sources.items()
            if source not in dt.GENERATED_RUN_SUBSTITUTIONS
        ]
        assert unlisted
        for source, text in unlisted:
            assert dt.substitute(source, text, "gen_demo") is text

        folder, record = run_folder(tmp_path, registry())
        with rr.activated(folder, record):
            for source, text in unlisted:
                assert dt.substitute(source, text, "gen_demo") is text
            sentinel = "arbitrary body"
            assert dt.substitute("skill:not-in-table", sentinel, "gen_demo") is sentinel

    def test_declared_none_and_any_variants(
        self, tmp_path: Path, all_sources: dict[str, str]
    ) -> None:
        declared_folder, declared_record = run_folder(
            tmp_path,
            with_cluster({"available": True, "id_variable": "school_code"}),
            sub="run_declared",
        )
        none_folder, none_record = run_folder(
            tmp_path,
            registry(),
            sub="run_none",
        )

        declared_results: dict[str, str] = {}
        with rr.activated(declared_folder, declared_record):
            for source, text in all_sources.items():
                if source in dt.GENERATED_RUN_SUBSTITUTIONS:
                    declared_results[source] = dt.substitute(
                        source, text, "gen_demo", output_dir=declared_folder
                    )

        none_results: dict[str, str] = {}
        with rr.activated(none_folder, none_record):
            for source, text in all_sources.items():
                if source in dt.GENERATED_RUN_SUBSTITUTIONS:
                    none_results[source] = dt.substitute(
                        source, text, "gen_demo", output_dir=none_folder
                    )

        saw_cluster_entry = False
        saw_any_only_source = False
        for source, entries in dt.GENERATED_RUN_SUBSTITUTIONS.items():
            original = all_sources[source]
            declared_text = declared_results[source]
            none_text = none_results[source]
            assert declared_text != original
            assert none_text != original
            assert "{cluster_id}" not in declared_text
            assert "{cluster_id}" not in none_text
            assert "{dataset}" not in declared_text
            assert "{dataset}" not in none_text
            assert "{sample_n}" not in declared_text
            assert "{sample_n}" not in none_text
            assert "{waves}" not in declared_text
            assert "{waves}" not in none_text

            def _expand(template: str, *, with_cluster_id: bool = False) -> str:
                out = (
                    template.replace("{dataset}", "the dataset")
                    .replace("{sample_n}", "120")
                    .replace("{waves}", '["start", "end"]')
                )
                if with_cluster_id:
                    out = out.replace("{cluster_id}", "school_code")
                return out

            has_cluster = False
            for old, _count, variants in entries:
                if "any" in variants:
                    assert old not in declared_text
                    assert old not in none_text
                    expected_any = _expand(variants["any"])
                    if expected_any:
                        assert expected_any in declared_text
                        assert expected_any in none_text
                elif set(variants) == {"none"}:
                    has_cluster = True
                    saw_cluster_entry = True
                    assert old in declared_text
                    assert old not in none_text
                    expected_none = _expand(variants["none"])
                    if expected_none:
                        assert expected_none in none_text
                        assert expected_none not in declared_text
                else:
                    has_cluster = True
                    saw_cluster_entry = True
                    assert old not in declared_text
                    assert old not in none_text
                    expected_declared = _expand(variants["declared"], with_cluster_id=True)
                    expected_none = _expand(variants["none"])
                    assert expected_declared in declared_text
                    assert expected_declared not in none_text
                    assert "school_code" in declared_text
                    if expected_none:
                        assert expected_none in none_text
                        assert expected_none not in declared_text

            if has_cluster:
                assert declared_text != none_text
            else:
                saw_any_only_source = True
                assert declared_text == none_text

        assert saw_cluster_entry
        assert saw_any_only_source

    def test_dataset_slot_quoted_and_fallback(
        self, tmp_path: Path, all_sources: dict[str, str]
    ) -> None:
        source = "prompt:writer_causal_soo.yaml"
        original = all_sources[source]
        _old, _count, variants = dt.GENERATED_RUN_SUBSTITUTIONS[source][0]
        assert "{dataset}" in variants["none"]
        assert "{dataset}" in variants["declared"]

        display = "Survey 2022 (Grade 8)"
        named_folder, named_record = run_folder(
            tmp_path,
            registry(display_name=display),
            sub="run_named",
        )
        with rr.activated(named_folder, named_record):
            named_text = dt.substitute(source, original, "gen_demo")

        expected_named = variants["none"].replace("{dataset}", '"' + display + '"')
        assert "{dataset}" not in named_text
        assert expected_named in named_text
        assert "The sample of " + display + "," not in named_text

        unnamed_folder, unnamed_record = run_folder(
            tmp_path,
            registry(),
            sub="run_unnamed",
        )
        with rr.activated(unnamed_folder, unnamed_record):
            unnamed_text = dt.substitute(source, original, "gen_demo")

        expected_unnamed = variants["none"].replace("{dataset}", "the dataset")
        assert "{dataset}" not in unnamed_text
        assert expected_unnamed in unnamed_text
        assert "The sample of the dataset," in unnamed_text

        declared_named = with_cluster({"available": True, "id_variable": "school_code"})
        declared_named["display_name"] = display
        declared_folder, declared_record = run_folder(
            tmp_path,
            declared_named,
            sub="run_declared_named",
        )
        with rr.activated(declared_folder, declared_record):
            declared_text = dt.substitute(source, original, "gen_demo")

        expected_declared = (
            variants["declared"]
            .replace("{cluster_id}", "school_code")
            .replace("{dataset}", '"' + display + '"')
        )
        assert "{dataset}" not in declared_text
        assert "{cluster_id}" not in declared_text
        assert expected_declared in declared_text

    def test_count_mismatch_raises_with_exact_message(
        self, tmp_path: Path, all_sources: dict[str, str]
    ) -> None:
        source = "prompt:problem_formulator_causal_soo.yaml"
        entries = dt.GENERATED_RUN_SUBSTITUTIONS[source]
        assert len(entries) == 1
        old, count, _variants = entries[0]
        original = all_sources[source]
        assert original.count(old) == count

        removed_text = original.replace(old, "", 1)
        doubled_text = original + "\n" + old

        folder, record = run_folder(tmp_path, registry())
        with rr.activated(folder, record):
            expected_removed = (
                "The text of "
                + source
                + " holds "
                + repr(old[:60])
                + " "
                + str(count - 1)
                + " times, and its words for a run with its own registry were written for "
                + str(count)
                + "; the prompt or skill changed after its words were written."
            )
            with pytest.raises(rr.RunRegistryError) as caught_removed:
                dt.substitute(source, removed_text, "gen_demo")
            assert str(caught_removed.value) == expected_removed

            expected_doubled = (
                "The text of "
                + source
                + " holds "
                + repr(old[:60])
                + " "
                + str(count + 1)
                + " times, and its words for a run with its own registry were written for "
                + str(count)
                + "; the prompt or skill changed after its words were written."
            )
            with pytest.raises(rr.RunRegistryError) as caught_doubled:
                dt.substitute(source, doubled_text, "gen_demo")
            assert str(caught_doubled.value) == expected_doubled


class TestSubstitutedSkill:
    def test_hand_written_and_unlisted_return_same_object(
        self, loaded_skills: list[Skill]
    ) -> None:
        by_name = {skill.name: skill for skill in loaded_skills}
        table_skill = by_name["causal-regression-adjustment"]
        for dataset_name in (*HAND_WRITTEN_DATASETS, None):
            assert dt.substituted_skill(table_skill, dataset_name) is table_skill

        unlisted_skill = next(
            skill
            for skill in loaded_skills
            if not skill.applicable_datasets
            and ("skill:" + skill.name) not in dt.GENERATED_RUN_SUBSTITUTIONS
        )
        assert dt.substituted_skill(unlisted_skill, "gen_demo") is unlisted_skill

    def test_generated_returns_new_skill_leaving_original_unchanged(
        self, tmp_path: Path, loaded_skills: list[Skill]
    ) -> None:
        by_name = {skill.name: skill for skill in loaded_skills}
        source_skill = copy.deepcopy(by_name["causal-regression-adjustment"])
        original_body = source_skill.body

        folder, record = run_folder(
            tmp_path,
            with_cluster({"available": True, "id_variable": "school_code"}),
        )
        with rr.activated(folder, record):
            expected_body = dt.substitute(
                "skill:" + source_skill.name, original_body, "gen_demo"
            )
            replaced = dt.substituted_skill(
                source_skill, "gen_demo", output_dir=folder
            )

        assert replaced is not source_skill
        assert replaced.name == source_skill.name
        assert replaced.body == expected_body
        assert replaced.body != original_body
        assert source_skill.body == original_body


class TestLoadPrompt:
    def test_hand_written_and_none_match_default_load_prompt(self) -> None:
        config = {"paths": {"agent_prompts": str(ROOT / "agent_prompts")}}
        task_types = _task_types()

        prompt_names: set[str] = set()
        for path in (ROOT / "agent_prompts").glob("*.yaml"):
            if ".v1." in path.name:
                continue
            name, _ = _split_prompt_stem(path.stem, task_types)
            prompt_names.add(name)
        assert prompt_names

        for name in sorted(prompt_names):
            for task_type in (None, *task_types):
                baseline = load_prompt(name, config, task_type)
                for dataset_name in (*HAND_WRITTEN_DATASETS, None):
                    loaded = load_prompt(name, config, task_type, dataset=dataset_name)
                    assert loaded == baseline, (name, task_type, dataset_name)

    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_generated_run_substitutes_table_prompts_only(
        self, tmp_path: Path, cluster_spec: dict[str, Any] | None
    ) -> None:
        config = {"paths": {"agent_prompts": str(ROOT / "agent_prompts")}}
        task_types = _task_types()
        table_prompt_sources = [
            source
            for source in dt.GENERATED_RUN_SUBSTITUTIONS
            if source.startswith("prompt:")
        ]
        known_prompt_sources = [
            "prompt:analyst_causal_soo.yaml",
            "prompt:analyst_causal_itr.yaml",
            "prompt:problem_formulator_causal_soo.yaml",
            "prompt:problem_formulator_causal_itr.yaml",
            "prompt:writer_causal_soo.yaml",
            "prompt:writer_causal_itr.yaml",
            "prompt:writer_psychometrics.yaml",
            "prompt:problem_formulator_psychometrics.yaml",
            "prompt:data_engineer_psychometrics.yaml",
        ]
        assert table_prompt_sources[: len(known_prompt_sources)] == known_prompt_sources

        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)
        with rr.activated(folder, record):
            for source in table_prompt_sources:
                filename = source[len("prompt:") :]
                agent_name, task_type = _split_prompt_stem(
                    Path(filename).stem, task_types
                )
                with open(ROOT / "agent_prompts" / filename, encoding="utf-8") as f:
                    raw = yaml.safe_load(f)
                loaded = load_prompt(agent_name, config, task_type, dataset="gen_demo")
                expected_prompt = dt.substitute(
                    source, raw["system_prompt"], "gen_demo"
                )
                assert loaded["system_prompt"] == expected_prompt
                assert loaded["system_prompt"] != raw["system_prompt"]
                assert {k: v for k, v in loaded.items() if k != "system_prompt"} == {
                    k: v for k, v in raw.items() if k != "system_prompt"
                }

            assert load_prompt("verifier", config, None, dataset="gen_demo") == (
                load_prompt("verifier", config, None)
            )
            assert load_prompt("no_such_agent", config, None, dataset="gen_demo") == {}


class TestGateSynthetic:
    def test_dataset_none_matches_present_behavior(self) -> None:
        leaf = _make_skill("generic-leaf")
        gated = _make_skill(
            "gated-mid",
            applicable_datasets=["hsls09_public"],
            references_skills=["generic-leaf"],
        )
        root = _make_skill("root", references_skills=["gated-mid"])
        by_name = {s.name: s for s in (root, gated, leaf)}

        without_arg = [s.name for s in resolve_references([root], by_name)]
        with_none = [s.name for s in resolve_references([root], by_name, dataset=None)]
        with_matching = [
            s.name for s in resolve_references([root], by_name, dataset="hsls09_public")
        ]
        assert without_arg == ["root", "gated-mid", "generic-leaf"]
        assert with_none == without_arg
        assert with_matching == without_arg

    def test_gated_referenced_skill_omitted_generic_reference_kept(self) -> None:
        leaf = _make_skill("generic-leaf")
        sibling = _make_skill("generic-sibling")
        gated = _make_skill(
            "gated-mid",
            applicable_datasets=["hsls09_public"],
            references_skills=["generic-leaf"],
        )
        root = _make_skill("root", references_skills=["gated-mid", "generic-sibling"])
        by_name = {s.name: s for s in (root, gated, leaf, sibling)}

        before = [s.name for s in resolve_references([root], by_name)]
        after = [s.name for s in resolve_references([root], by_name, dataset="gen_demo")]
        assert before == ["root", "gated-mid", "generic-leaf", "generic-sibling"]
        assert after == ["root", "generic-leaf", "generic-sibling"]

    def test_matched_skill_never_left_out(self) -> None:
        leaf = _make_skill("generic-leaf")
        other_gated = _make_skill("other-gated", applicable_datasets=["hsls09_public"])
        matched_gated = _make_skill(
            "matched-gated",
            applicable_datasets=["hsls09_public"],
            references_skills=["other-gated", "generic-leaf"],
        )
        by_name = {s.name: s for s in (matched_gated, other_gated, leaf)}

        after = [
            s.name
            for s in resolve_references([matched_gated], by_name, dataset="gen_demo")
        ]
        assert after == ["matched-gated", "generic-leaf"]

        # A skill skipped as a reference is still included when it also appears in matched.
        referrer = _make_skill("referrer", references_skills=["matched-gated"])
        by_name["referrer"] = referrer
        after_both = [
            s.name
            for s in resolve_references(
                [referrer, matched_gated], by_name, dataset="gen_demo"
            )
        ]
        assert after_both == ["referrer", "generic-leaf", "matched-gated"]

    def test_cycle_and_missing_reference_through_gated_skill(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        leaf = _make_skill("generic-leaf")
        gated_alpha = _make_skill(
            "gated-alpha",
            applicable_datasets=["hsls09_public"],
            references_skills=["gated-beta"],
        )
        gated_beta = _make_skill(
            "gated-beta",
            applicable_datasets=["hsls09_public"],
            references_skills=["gated-alpha", "missing-ref", "generic-leaf"],
        )
        root = _make_skill("root", references_skills=["gated-alpha"])
        by_name = {s.name: s for s in (root, gated_alpha, gated_beta, leaf)}

        with caplog.at_level(logging.WARNING, logger="src.skills.composer"):
            composed = resolve_references([root], by_name, dataset="gen_demo")

        assert [s.name for s in composed] == ["root", "generic-leaf"]
        assert any("cycle" in rec.message.lower() for rec in caplog.records)
        assert any("missing-ref" in rec.message for rec in caplog.records)


class TestGateMeasured:
    def test_gate_losses_match_measured_table(self) -> None:
        skill_registry = SkillRegistry(ROOT / "skills")
        all_skills = skill_registry.all()
        by_name = {skill.name: skill for skill in all_skills}
        stages = sorted(
            {stage for skill in all_skills for stage in skill.applicable_stages}
        )
        task_types = _task_types()

        visited: set[tuple[str, str, str]] = set()
        for dataset in HAND_WRITTEN_DATASETS:
            for task_type in task_types:
                caps = _resolve_skill_caps(task_type)
                for stage in stages:
                    visited.add((dataset, task_type, stage))
                    matched = skill_registry.match(
                        stage=stage,
                        task_type=task_type,
                        dataset=dataset,
                        context="",
                        top_k_per_layer=caps,
                    )
                    before = [s.name for s in resolve_references(matched, by_name)]
                    after = [
                        s.name
                        for s in resolve_references(matched, by_name, dataset=dataset)
                    ]
                    after_set = set(after)
                    lost = tuple(name for name in before if name not in after_set)
                    expected_lost = GATE_LOSSES.get((dataset, task_type, stage), ())
                    assert lost == expected_lost, (
                        dataset,
                        task_type,
                        stage,
                        lost,
                        expected_lost,
                    )
                    assert after == [
                        name for name in before if name not in set(expected_lost)
                    ], (dataset, task_type, stage)

        assert set(GATE_LOSSES).issubset(visited)


class TestMatchAndCompose:
    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_match_and_compose_generated_run(
        self, tmp_path: Path, cluster_spec: dict[str, Any] | None
    ) -> None:
        skill_registry = SkillRegistry(ROOT / "skills")
        all_skills = skill_registry.all()
        original_bodies = {skill.name: skill.body for skill in all_skills}
        dataset_specific = {
            skill.name for skill in all_skills if skill.applicable_datasets
        }
        stages = sorted(
            {stage for skill in all_skills for stage in skill.applicable_stages}
        )
        task_types = _task_types()

        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)

        saw_substituted = False
        with rr.activated(folder, record):
            for task_type in task_types:
                caps = _resolve_skill_caps(task_type)
                for stage in stages:
                    composed = skill_registry.match_and_compose(
                        stage=stage,
                        task_type=task_type,
                        dataset="gen_demo",
                        context="",
                        top_k_per_layer=caps,
                    )
                    for skill in composed:
                        assert skill.name not in dataset_specific, (
                            task_type,
                            stage,
                            skill.name,
                        )
                        source = "skill:" + skill.name
                        stored = skill_registry.get(skill.name)
                        assert stored is not None
                        assert stored.body == original_bodies[skill.name]
                        if source in dt.GENERATED_RUN_SUBSTITUTIONS:
                            saw_substituted = True
                            expected_body = dt.substitute(
                                source, original_bodies[skill.name], "gen_demo"
                            )
                            assert skill.body == expected_body
                            assert skill.body != original_bodies[skill.name]
                            assert skill is not stored
                        else:
                            assert skill.body == original_bodies[skill.name]

        assert saw_substituted
        for name, body in original_bodies.items():
            stored = skill_registry.get(name)
            assert stored is not None and stored.body == body


class TestOrchestratorAgents:
    @pytest.mark.parametrize("task_type", ["causal_soo", "causal_itr"])
    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_analyst_and_problem_formulator_have_no_d1(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        task_type: str,
        cluster_spec: dict[str, Any] | None,
    ) -> None:
        def no_model_call(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("batch 56a-1 tests make no model call")

        for env_name in KEY_VARIABLES:
            monkeypatch.setenv(env_name, PLACEHOLDER)
        monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
        monkeypatch.setattr(BaseAgent, "call_llm", no_model_call)

        config = load_config(str(ROOT / "config.yaml"))
        config["findings_memory"]["enabled"] = False
        config["paths"]["raw_data"] = str(tmp_path / "raw")

        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)

        with rr.activated(folder, record):
            ctx = PipelineContext(
                dataset_name="gen_demo",
                task_type=task_type,
                raw_data_path="",
                output_dir=str(folder),
                run_registry=dict(record),
            )
            orch = Orchestrator(ctx, config, config_path="")
            orch.findings_memory = None

        agents = _agents_by_key(orch)
        assert "analyst" in agents, f"Analyst agent not found on Orchestrator: {sorted(agents)}"
        assert "problem_formulator" in agents, (
            f"ProblemFormulator agent not found on Orchestrator: {sorted(agents)}"
        )

        d1_word = re.compile(r"\bD1\b")
        for key in ("analyst", "problem_formulator"):
            prompt_text = agents[key].system_prompt
            assert not d1_word.search(prompt_text), (task_type, key)
            if cluster_spec is not None:
                assert "school_code" in prompt_text, (task_type, key)


class TestProblemFormulatorSentence:
    def test_hand_written_and_mock_keep_present_sentence(self) -> None:
        pf = MagicMock(spec=ProblemFormulator)
        pf.ctx = SimpleNamespace(
            task_type="causal_soo",
            dataset_name="hsls09_public",
            locked_research_spec=None,
            research_spec=None,
            log=[],
        )
        msg_hsls = ProblemFormulator._build_user_message(
            pf,
            registry={},
            task_template={},
            s2_context={},
            user_prompt=None,
            revision_instructions=None,
            locked_research_spec={"task_type": "causal_soo"},
        )
        assert PRESENT_PF_SENTENCE in msg_hsls

        pf_mock = MagicMock(spec=ProblemFormulator)
        pf_mock.ctx = MagicMock()
        msg_mock = ProblemFormulator._build_user_message(
            pf_mock,
            registry={},
            task_template={},
            s2_context={},
            user_prompt=None,
            revision_instructions=None,
            locked_research_spec={"task_type": "causal_soo"},
        )
        assert PRESENT_PF_SENTENCE in msg_mock

    def test_generated_run_uses_new_sentence(self, tmp_path: Path) -> None:
        folder, record = run_folder(tmp_path, registry())
        pf = MagicMock(spec=ProblemFormulator)
        pf.ctx = SimpleNamespace(
            task_type="causal_soo",
            dataset_name="gen_demo",
            locked_research_spec=None,
            research_spec=None,
            log=[],
        )
        with rr.activated(folder, record):
            msg = ProblemFormulator._build_user_message(
                pf,
                registry={},
                task_template={},
                s2_context={},
                user_prompt=None,
                revision_instructions=None,
                locked_research_spec={"task_type": "causal_soo"},
            )
        assert GENERATED_PF_SENTENCE in msg
        assert "hsls09-causal-conventions" not in msg


class TestWriterTemplate:
    @staticmethod
    def _stand_in_writer(tmp_path: Path, dataset_name: str | None) -> Writer:
        ctx = PipelineContext(
            dataset_name="hsls09_public" if dataset_name is None else dataset_name,
            raw_data_path=str(tmp_path / "raw.csv"),
            output_dir=str(tmp_path),
        )
        if dataset_name is None:
            ctx.dataset_name = None  # type: ignore[assignment]
        writer = Writer.__new__(Writer)
        writer.ctx = ctx
        writer.agent_name = "writer"
        writer.config = {
            "models": {"writer": "deepseek-v4-pro"},
            "llm_provider": "deepseek",
            "deepseek": {"models": {"writer": "deepseek-v4-pro"}},
            "pipeline": {"random_state": 42},
            "paths": {"agent_prompts": "agent_prompts/"},
            "sandbox": {"enabled": False},
            "writer": {"outline_first": True},
        }
        return writer

    def test_template_text_for_run_generated_and_hand_written(
        self, tmp_path: Path
    ) -> None:
        conference_file = (
            ROOT / "templates" / "paper_template_v2.tex"
        ).read_text(encoding="utf-8")
        journal_file = (
            ROOT / "templates" / "paper_template_journal.tex"
        ).read_text(encoding="utf-8")

        folder, record = run_folder(tmp_path, registry())
        gen_writer = self._stand_in_writer(folder, "gen_demo")
        with rr.activated(folder, record):
            gen_conference = gen_writer._template_text_for_run("conference", None)
            gen_journal = gen_writer._template_text_for_run("journal", None)

        assert "This study was conducted using the" not in gen_conference
        assert "This paper was generated by EDM-ARS" in gen_conference
        assert gen_conference != conference_file
        assert gen_journal == journal_file
        # Exactly the file without the table's one old text (the review's S2).
        old = dt.GENERATED_RUN_SUBSTITUTIONS["template:conference"][0][0]
        assert conference_file.count(old) == 1
        assert gen_conference == conference_file.replace(old, "", 1)

        for dataset_name in (*HAND_WRITTEN_DATASETS, None):
            writer = self._stand_in_writer(tmp_path, dataset_name)
            assert writer._template_text_for_run("conference", None) == conference_file, (
                dataset_name
            )
            assert writer._template_text_for_run("journal", None) == journal_file, (
                dataset_name
            )

    @pytest.mark.parametrize("style", ["conference", "journal"])
    def test_run_reaches_template_text_for_run_with_the_resolved_style(
        self, tmp_path: Path, style: str
    ) -> None:
        # The review's S1: Writer.run itself asks _template_text_for_run for the template,
        # with the style and profile it resolved, and hands the text it returns to the
        # user message. The steps before that call are patched on this one stand-in, and
        # the stand-in message builder stops the run there, before any model call.
        writer = self._stand_in_writer(tmp_path, "hsls09_public")
        profile = object()
        calls: list[tuple[Any, Any]] = []
        handed_on: dict[str, Any] = {}
        returned = "TEMPLATE TEXT FOR THIS RUN"

        class Reached(Exception):
            pass

        def record(venue_format: Any, venue_profile: Any = None) -> str:
            calls.append((venue_format, venue_profile))
            return returned

        def message(**kwargs: Any) -> str:
            # The run's next step receives the text the method returned.
            handed_on.update(kwargs)
            raise Reached

        writer._sanitize_paper_ids = lambda lit: lit  # type: ignore[method-assign]
        writer._write_numbers_tex = lambda report, results: {}  # type: ignore[method-assign]
        writer._write_generated_tables = lambda results, report: {}  # type: ignore[method-assign]
        writer._write_figure_sidecars = lambda results, report: {}  # type: ignore[method-assign]
        writer._build_writer_contract = lambda *args: ""  # type: ignore[method-assign]
        writer._build_bibtex = lambda lit: ""  # type: ignore[method-assign]
        writer._resolve_writing_style = lambda: (style, profile)  # type: ignore[method-assign]
        writer._template_text_for_run = record  # type: ignore[method-assign]
        writer._build_user_message = message  # type: ignore[method-assign]

        with pytest.raises(Reached):
            writer.run(
                research_spec={},
                literature_context={},
                data_report={},
                results_object={},
                review_report={},
            )
        assert calls == [(style, profile)]
        assert handed_on["template_text"] == returned


class TestNewEntriesAndWriterPromptsClean:
    FORBIDDEN_TERMS: tuple[str, ...] = (
        "HSLS",
        "HSLS:09",
        "NCES",
        "D1",
        "public-use",
        "9th",
    )
    WRITER_PROMPTS: tuple[str, ...] = (
        "prompt:writer_causal_soo.yaml",
        "prompt:writer_causal_itr.yaml",
        "prompt:writer_psychometrics.yaml",
    )

    #: The sources 56a-2a substitutes (and the template's).
    SIX_SOURCES: tuple[str, ...] = (
        "template:conference",
        "prompt:writer_causal_soo.yaml",
        "prompt:writer_causal_itr.yaml",
        "prompt:writer_psychometrics.yaml",
        "skill:causal-estimand-definition",
        "skill:paper-section-content-prediction",
    )

    def test_no_new_text_of_the_table_holds_a_forbidden_term(self) -> None:
        # Every entry of the table, not a slice (the review's C1): an entry a later
        # batch appends is covered too.
        patterns = [
            (term, re.compile(rf"\b{re.escape(term)}\b"))
            for term in self.FORBIDDEN_TERMS
        ]
        entries_checked = 0
        for source, entries in dt.GENERATED_RUN_SUBSTITUTIONS.items():
            for idx, (_old, _count, variants) in enumerate(entries):
                entries_checked += 1
                for key, value in variants.items():
                    for term, pattern in patterns:
                        assert not pattern.search(value), (source, idx, key, term)
        assert entries_checked >= 55

    def test_att_example_defines_the_att(self, all_sources: dict[str, str]) -> None:
        # The review's M1: the example is E[Y(1) - Y(0) | T=1], the skill's own row.
        source = "skill:causal-estimand-definition"
        formula = "E[Y(1) - Y(0) | T=1]"
        assert formula in all_sources[source]
        example = dt.GENERATED_RUN_SUBSTITUTIONS[source][1][2]["any"]
        assert example.startswith("**ATT example:**")
        assert "`" + formula + "`" in example
        assert "among the treated units" in example
        assert "instead been" not in example
        assert "stayed" not in example

    def test_psychometric_missingness_names_data_report(self) -> None:
        # The review's M3: the Writer is shown data_report.json, not the manifest or the
        # registry, and is told not to infer a source the report does not record.
        entries = dt.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]
        assert len(entries) >= 2
        for _old, _count, variants in entries[:2]:
            for value in variants.values():
                assert "data_report.json" in value
                assert "manifest" not in value
                assert "registry" not in value
        assert "never infer one" in entries[0][2]["any"]
        assert "say that the data do not show it" in entries[1][2]["any"]

    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_causal_writer_prompts_cluster_words_fit_the_cluster_kind(
        self,
        tmp_path: Path,
        all_sources: dict[str, str],
        cluster_spec: dict[str, Any] | None,
    ) -> None:
        # The review's M2: with no cluster column, nothing in the Writer's prompt asks
        # for cluster-robust intervals or clustered standard errors.
        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)
        with rr.activated(folder, record):
            for source in ("prompt:writer_causal_soo.yaml", "prompt:writer_causal_itr.yaml"):
                text = dt.substitute(source, all_sources[source], "gen_demo")
                if cluster_spec is None:
                    assert re.findall(r"(?<!not )cluster-robust", text) == [], source
                    assert "clustered SE" not in text, source
                    assert "cluster-aware" not in text, source
                    assert "+ 95% CI as each method's record gives it" in text, source
                    assert "not reflected in the standard errors" in text, source
                else:
                    assert "+ 95% CI cluster-robust on `school_code`." in text, source
                    assert "standard errors clustered on `school_code` only" in text, source
                    assert "clustered SE only" not in text, source

    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    def test_six_sources_name_no_variable_of_the_hsls_shape_and_no_hsls09_skill(
        self,
        tmp_path: Path,
        all_sources: dict[str, str],
        cluster_spec: dict[str, Any] | None,
    ) -> None:
        # #69 completed: the estimand skill's deferred-skill pointer and its variable
        # example are gone for a run with its own registry, as in the other five sources.
        # A letter, a digit 1 to 5 and a letter, then any letters, digits or underscores: also
        # the names with digits inside (a weight's name, say).
        shape = re.compile(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b")
        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        folder, record = run_folder(tmp_path, content)
        with rr.activated(folder, record):
            for source in self.SIX_SOURCES:
                text = dt.substitute(source, all_sources[source], "gen_demo")
                assert shape.findall(text) == [], source
                assert "hsls09-" not in text, source

    @pytest.mark.parametrize(
        "cluster_spec",
        [
            pytest.param({"available": True, "id_variable": "school_code"}, id="declared"),
            pytest.param(None, id="none"),
        ],
    )
    @pytest.mark.parametrize(
        "display_name",
        [
            pytest.param("Survey 2022 (Grade 8)", id="named"),
            pytest.param(None, id="unnamed"),
        ],
    )
    def test_writer_prompts_substituted_have_no_forbidden_terms(
        self,
        tmp_path: Path,
        all_sources: dict[str, str],
        cluster_spec: dict[str, Any] | None,
        display_name: str | None,
    ) -> None:
        content = with_cluster(cluster_spec) if cluster_spec is not None else registry()
        if display_name is not None:
            content["display_name"] = display_name
        folder, record = run_folder(tmp_path, content)

        patterns = [
            (term, re.compile(rf"\b{re.escape(term)}\b"))
            for term in self.FORBIDDEN_TERMS
        ]
        with rr.activated(folder, record):
            for source in self.WRITER_PROMPTS:
                substituted = dt.substitute(source, all_sources[source], "gen_demo")
                assert substituted != all_sources[source], source
                assert "{dataset}" not in substituted, source
                assert "{cluster_id}" not in substituted, source
                for term, pattern in patterns:
                    assert not pattern.search(substituted), (
                        source,
                        cluster_spec,
                        display_name,
                        term,
                    )
