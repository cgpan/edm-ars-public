"""Batch 56b-1: psychometric text substitutions and Data Engineer raw-file wording.

Synthetic registries only, named ``gen_...``, with neutral lower-case variable
names, in temporary folders. No model call, no network, no writes outside
``tmp_path``.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml

from src import dataset_texts as dt
from src import display_text
from src import error_taxonomy as et
from src import figure_contract
from src import registry_resolver as rr
from src.agents.data_engineer import DataEngineer
from src.skills import load_skills_from_directory

ROOT = Path(__file__).resolve().parent.parent

HAND_WRITTEN_DATASETS: tuple[str, ...] = (
    "hsls09_public",
    "els_2002",
    "did_els_hsls_panel",
    "assistments_0910",
)

PSYCHOMETRIC_ENTRY_COUNTS: tuple[tuple[str, int], ...] = (
    ("prompt:problem_formulator_psychometrics.yaml", 2),
    ("prompt:data_engineer_psychometrics.yaml", 3),
    ("skill:r-bridge-execution", 3),
    ("skill:psychometrics-measurement-protocol", 8),
)

#: Independent key phrases pinned for each substituted psychometric source
#: (fresh review S2: prevents empty-string substitutions from passing).
EXPECTED_SUBSTITUTED_PHRASES: dict[str, tuple[str, ...]] = {
    "prompt:problem_formulator_psychometrics.yaml": (
        "item missingness need not be at random",
        "data_report.json will record the missingness.",
        "PSY-02: ordinal items in CFA/invariance",
    ),
    "prompt:data_engineer_psychometrics.yaml": (
        "Reads analytic_input.csv, the host's extraction of the data",
        "If items in `analytic_input.csv` are text labels and the spec carries",
        "emptied the reserved codes stated by the user message's rule",
        "keeping all valid response codes.",
    ),
    "skill:r-bridge-execution": (
        "the dataset's reserved codes must\n  already be NaN.",
        'pairwise polychoric correlations (`missing="pairwise"`, never FIML)',
        "(`edm-ars-sandbox:r4`",
    ),
    "skill:psychometrics-measurement-protocol": (
        'when estimator_plan.ordinal_items is true, categorical WLSMV (missing="pairwise") is primary',
        "Item missingness need not be at random",
        "Missingness and the population the analytic sample describes",
        "Estimator & missingness honesty",
        'available-item rest-mean (`method="available_rest_mean"`)',
    ),
}

FORBIDDEN_PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("HSLS", r"HSLS", re.IGNORECASE),
    ("NCES", r"NCES", 0),
    ("4-point", r"4-point", re.IGNORECASE),
    ("Raw Data File Path", r"Raw Data File Path", re.IGNORECASE),
    ("legitimate skip", r"legitimate skip", re.IGNORECASE),
    ("legit-skip", r"legit-skip", re.IGNORECASE),
    ("enrolled in the subject", r"enrolled in the subject", re.IGNORECASE),
    ("enrolled students", r"enrolled\s+students", re.IGNORECASE),
    ("enrolled-population", r"enrolled-population", re.IGNORECASE),
    ("ELS", r"\bELS\b", 0),
    ("HSLS-shaped variable name", r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", 0),
)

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
    return sources


@pytest.fixture(scope="module")
def all_sources() -> dict[str, str]:
    return _load_sources()


def _assert_psychometric_sources_clean(all_sources: dict[str, str]) -> None:
    for source, expected_count in PSYCHOMETRIC_ENTRY_COUNTS:
        assert source in all_sources, "missing source: " + source
        entries = dt.GENERATED_RUN_SUBSTITUTIONS.get(source)
        assert entries is not None, "missing substitution table key: " + source
        assert len(entries) == expected_count, (
            source
            + ": expected "
            + str(expected_count)
            + " entries, got "
            + str(len(entries))
        )
        substituted = dt.substitute(source, all_sources[source], "gen_demo")
        for label, pattern, flags in FORBIDDEN_PATTERNS:
            match = re.search(pattern, substituted, flags)
            assert match is None, (
                source
                + " still contains forbidden "
                + label
                + ": "
                + repr(match.group(0))
            )
        for expected_phrase in EXPECTED_SUBSTITUTED_PHRASES[source]:
            assert expected_phrase in substituted, (
                source + " missing pinned phrase: " + repr(expected_phrase)
            )
        for _old, _count, variants in entries:
            assert "any" in variants, source + " entry missing 'any' variant"
            assert variants["any"] in substituted, (
                source + " missing substituted text: " + repr(variants["any"][:60])
            )


def _stand_in_de_message(
    folder: Path,
    *,
    frame_data: dict[str, list[Any]],
    spec: dict[str, Any],
    manifest: Any | None = None,
    raw_text: str | None = None,
    reg: dict[str, Any] | None = None,
    has_dataset_name: bool = False,
    dataset_name: Any = None,
    extraction_failed: str | None = None,
) -> DataEngineer:
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "analytic_input.csv"
    df = pd.DataFrame(frame_data)
    df.to_csv(csv_path, index=False)
    manifest_path = folder / "data_manifest.json"
    if raw_text is not None:
        manifest_path.write_text(raw_text, encoding="utf-8")
    elif manifest is not None:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    de = object.__new__(DataEngineer)
    if has_dataset_name:
        de.ctx = SimpleNamespace(output_dir=str(folder), dataset_name=dataset_name)
    else:
        de.ctx = SimpleNamespace(output_dir=str(folder))
    de._spec = copy.deepcopy(spec)
    de._registry = copy.deepcopy(reg) if reg is not None else {}
    if extraction_failed is None:
        de._extraction = SimpleNamespace(
            path=str(csv_path),
            manifest_path=str(manifest_path),
            n_rows=len(df),
            n_columns=len(df.columns),
            columns=list(df.columns),
        )
        de._extraction_failed = None
    else:
        de._extraction = None
        de._extraction_failed = extraction_failed
    de._derived_manifest = lambda: {}
    de._treatment_instruction_lines = lambda: []
    return de


def _data_engineer_class_ast() -> ast.ClassDef:
    source_path = ROOT / "src" / "agents" / "data_engineer.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DataEngineer":
            return node
    raise AssertionError("DataEngineer class not found in src/agents/data_engineer.py")


def _add_parts(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _add_parts(node.left) + _add_parts(node.right)
    return [node]


def _maximal_add_chains(node: ast.AST) -> list[list[ast.AST]]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = _add_parts(node)
        chains = [parts]
        for part in parts:
            chains.extend(_maximal_add_chains(part))
        return chains
    chains: list[list[ast.AST]] = []
    for child in ast.iter_child_nodes(node):
        chains.extend(_maximal_add_chains(child))
    return chains


def _is_raw_file_words_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_raw_file_words"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and not node.args
        and not node.keywords
    )


def _render_add_chain(parts: list[ast.AST], raw_words: str) -> str:
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            chunks.append(part.value)
        elif _is_raw_file_words_call(part):
            chunks.append(raw_words)
        else:
            chunks.append("<expr>")
    return "".join(chunks)


def test_psychometric_sources_substituted_declared_cluster(
    tmp_path: Path, all_sources: dict[str, str]
) -> None:
    content = with_cluster({"available": True, "id_variable": "site_id"})
    folder, record = run_folder(tmp_path, content, sub="run_cluster")
    with rr.activated(folder, record):
        assert rr.active() is not None
        texts = dt.texts_for_dataset("gen_demo")
        assert texts.clusters == dt.CLUSTERS_DECLARED
        assert texts.cluster_id == "site_id"
        _assert_psychometric_sources_clean(all_sources)


def test_psychometric_sources_substituted_no_cluster(
    tmp_path: Path, all_sources: dict[str, str]
) -> None:
    folder, record = run_folder(tmp_path, registry(), sub="run_none")
    with rr.activated(folder, record):
        assert rr.active() is not None
        texts = dt.texts_for_dataset("gen_demo")
        assert texts.clusters == dt.CLUSTERS_NONE
        assert texts.cluster_id is None
        _assert_psychometric_sources_clean(all_sources)


def test_psychometric_sources_unchanged_for_hand_written_and_none(
    all_sources: dict[str, str],
) -> None:
    for source, _count in PSYCHOMETRIC_ENTRY_COUNTS:
        raw = all_sources[source]
        for name in (*HAND_WRITTEN_DATASETS, None):
            assert dt.substitute(source, raw, name) == raw


def test_raw_file_words_hand_written_none_and_generated() -> None:
    for name in (*HAND_WRITTEN_DATASETS, None, ""):
        assert dt.raw_file_words(name) == "raw CSV"
    assert dt.raw_file_words("gen_demo") == "raw data file"


def test_data_engineer_raw_file_words_helper(tmp_path: Path) -> None:
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(tmp_path))
    assert de._raw_file_words() == "raw CSV"
    for name in (*HAND_WRITTEN_DATASETS, None):
        de.ctx = SimpleNamespace(output_dir=str(tmp_path), dataset_name=name)
        assert de._raw_file_words() == "raw CSV"
    de.ctx = SimpleNamespace(output_dir=str(tmp_path), dataset_name="gen_demo")
    assert de._raw_file_words() == "raw data file"


def test_data_engineer_message_extraction_done(tmp_path: Path) -> None:
    folder = tmp_path / "de_done"
    reg = registry()
    reg_yaml = yaml.safe_dump(reg, sort_keys=False)
    spec = {"outcome": "passed", "predictors": ["score", "gender"]}
    frame_data = {
        "passed": [0, 1, 0, 1],
        "score": [1.0, 2.0, 3.0, 4.0],
        "gender": ["a", "b", "a", "b"],
    }
    base_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest={},
        reg=reg,
        has_dataset_name=False,
    )
    baseline = base_de._build_user_message(spec, reg_yaml, None)
    assert "RAW_DATA_PATH is unset and the raw CSV is not mounted" in baseline

    for name in (*HAND_WRITTEN_DATASETS, None):
        de = _stand_in_de_message(
            folder,
            frame_data=frame_data,
            spec=spec,
            manifest={},
            reg=reg,
            has_dataset_name=True,
            dataset_name=name,
        )
        assert de._build_user_message(spec, reg_yaml, None) == baseline

    gen_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest={},
        reg=reg,
        has_dataset_name=True,
        dataset_name="gen_demo",
    )
    gen_msg = gen_de._build_user_message(spec, reg_yaml, None)
    assert "raw CSV" not in gen_msg
    assert "raw data file" in gen_msg
    assert "RAW_DATA_PATH is unset and the raw data file is not mounted" in gen_msg


def test_data_engineer_message_extraction_failed(tmp_path: Path) -> None:
    folder = tmp_path / "de_failed"
    reg = registry()
    reg_yaml = yaml.safe_dump(reg, sort_keys=False)
    spec = {"outcome": "passed", "predictors": ["score", "gender"]}
    frame_data = {
        "passed": [0, 1],
        "score": [1.0, 2.0],
        "gender": ["a", "b"],
    }
    base_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest={},
        reg=reg,
        has_dataset_name=False,
        extraction_failed="simulated extraction failure",
    )
    baseline = base_de._build_user_message(spec, reg_yaml, None)
    assert "Do NOT attempt to read the raw CSV and do not fabricate data." in baseline

    for name in (*HAND_WRITTEN_DATASETS, None):
        de = _stand_in_de_message(
            folder,
            frame_data=frame_data,
            spec=spec,
            manifest={},
            reg=reg,
            has_dataset_name=True,
            dataset_name=name,
            extraction_failed="simulated extraction failure",
        )
        assert de._build_user_message(spec, reg_yaml, None) == baseline

    gen_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest={},
        reg=reg,
        has_dataset_name=True,
        dataset_name="gen_demo",
        extraction_failed="simulated extraction failure",
    )
    gen_msg = gen_de._build_user_message(spec, reg_yaml, None)
    assert "raw CSV" not in gen_msg
    assert "raw data file" in gen_msg
    assert (
        "Do NOT attempt to read the raw data file and do not fabricate data."
        in gen_msg
    )


def test_classify_execution_result_and_error_hints() -> None:
    assert "raw CSV" in et._OOM_HINT
    classes_by_code = {code: hint for code, _pat, hint in et.CLASSES}
    assert "raw CSV" in classes_by_code["out_of_memory"]

    cases: tuple[dict[str, Any], ...] = (
        {"oom_killed": True},
        {"returncode": 137},
        {"returncode": -9},
        {"stderr": "MemoryError"},
    )
    for case in cases:
        baseline = et.classify_execution_result(**case)
        assert baseline.code == "out_of_memory"
        assert "raw CSV" in baseline.hint
        for name in (*HAND_WRITTEN_DATASETS, None):
            got = et.classify_execution_result(**case, dataset_name=name)
            assert got.code == "out_of_memory"
            assert got.hint == baseline.hint
        gen = et.classify_execution_result(**case, dataset_name="gen_demo")
        assert gen.code == "out_of_memory"
        assert "raw CSV" not in gen.hint
        assert "raw data file" in gen.hint
        assert gen.hint == baseline.hint.replace("raw CSV", "raw data file")

    err_base = et.classify_execution_error("MemoryError")
    assert err_base.code == "out_of_memory"
    assert "raw CSV" in err_base.hint
    for name in (*HAND_WRITTEN_DATASETS, None):
        err_hw = et.classify_execution_error("MemoryError", dataset_name=name)
        assert err_hw.code == "out_of_memory"
        assert err_hw.hint == err_base.hint
    err_gen = et.classify_execution_error("MemoryError", dataset_name="gen_demo")
    assert err_gen.code == "out_of_memory"
    assert "raw CSV" not in err_gen.hint
    assert "raw data file" in err_gen.hint
    assert err_gen.hint == err_base.hint.replace("raw CSV", "raw data file")

    # Fresh review S2: non-OOM hints (notably dtype, which says "Read the CSV"
    # about analytic_input.csv) must stay identical for generated runs.
    dtype_stderr = "TypeError: unsupported operand type(s) for +: 'int' and 'str'"
    dtype_res_base = et.classify_execution_result(stderr=dtype_stderr, returncode=1)
    assert dtype_res_base.code == "dtype"
    assert "Read the CSV" in dtype_res_base.hint
    for name in (*HAND_WRITTEN_DATASETS, None, "gen_demo"):
        got = et.classify_execution_result(
            stderr=dtype_stderr, returncode=1, dataset_name=name
        )
        assert got.code == "dtype"
        assert got.hint == dtype_res_base.hint
        got_err = et.classify_execution_error(dtype_stderr, dataset_name=name)
        assert got_err.code == "dtype"
        assert got_err.hint == dtype_res_base.hint


def test_data_engineer_message_spss_psychometric_manifest(tmp_path: Path) -> None:
    """Fresh review C1: verify _build_user_message with a psychometric spec and SPSS manifest."""
    folder = tmp_path / "de_spss_psy"
    reg = registry(data_file="gen_demo/demo.sav")
    reg_yaml = yaml.safe_dump(reg, sort_keys=False)
    spec = {
        "task_type": "psychometrics",
        "scale_name": "demo_scale",
        "item_columns": ["item_a", "item_b"],
        "grouping_vars": ["gender"],
    }
    frame_data = {
        "item_a": [1, 2, 3, 4],
        "item_b": [4, 3, 2, 1],
        "gender": ["a", "b", "a", "b"],
    }
    spss_manifest = {
        "source_kind": "sav",
        "columns": {
            "item_a": {"reserved_code_cells": {"99": 5}},
            "item_b": {"reserved_code_cells": {}},
            "gender": {"reserved_code_cells": {}},
        },
    }
    base_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest=spss_manifest,
        reg=reg,
        has_dataset_name=False,
    )
    baseline = base_de._build_user_message(spec, reg_yaml, None)
    assert "RAW_DATA_PATH is unset and the raw CSV is not mounted" in baseline
    assert "values and the ranges the data file itself declares as missing" in baseline

    for name in (*HAND_WRITTEN_DATASETS, None):
        de = _stand_in_de_message(
            folder,
            frame_data=frame_data,
            spec=spec,
            manifest=spss_manifest,
            reg=reg,
            has_dataset_name=True,
            dataset_name=name,
        )
        assert de._build_user_message(spec, reg_yaml, None) == baseline

    gen_de = _stand_in_de_message(
        folder,
        frame_data=frame_data,
        spec=spec,
        manifest=spss_manifest,
        reg=reg,
        has_dataset_name=True,
        dataset_name="gen_demo",
    )
    gen_msg = gen_de._build_user_message(spec, reg_yaml, None)
    assert "raw CSV" not in gen_msg
    assert "RAW_DATA_PATH is unset and the raw data file is not mounted" in gen_msg
    assert "values and the ranges the data file itself declares as missing" in gen_msg


def test_data_engineer_passes_dataset_name_to_classifier() -> None:
    de_cls = _data_engineer_class_ast()
    calls: list[ast.Call] = []
    for node in ast.walk(de_cls):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "classify_execution_result"
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "classify_execution_result"
            ):
                calls.append(node)
    assert len(calls) == 1, "expected 1 classify_execution_result call in DataEngineer"
    call = calls[0]
    ds_kw = next((kw for kw in call.keywords if kw.arg == "dataset_name"), None)
    assert ds_kw is not None, "classify_execution_result call must pass dataset_name"
    val = ds_kw.value
    assert isinstance(val, ast.Call)
    assert isinstance(val.func, ast.Name) and val.func.id == "getattr"
    assert len(val.args) == 3
    target, attr_name, default_val = val.args
    assert (
        isinstance(target, ast.Attribute)
        and target.attr == "ctx"
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    )
    assert isinstance(attr_name, ast.Constant) and attr_name.value == "dataset_name"
    assert isinstance(default_val, ast.Constant) and default_val.value is None


def test_data_engineer_other_three_sites_use_raw_file_words() -> None:
    de_cls = _data_engineer_class_ast()
    chains = _maximal_add_chains(de_cls)
    site_checks: tuple[tuple[str, str, str], ...] = (
        (
            "must not fall back to the ",
            "must not fall back to the raw CSV (",
            "must not fall back to the raw data file (",
        ),
        (
            "DataEngineer must read only analytic_input.csv; the ",
            "DataEngineer must read only analytic_input.csv; the raw CSV is not available to its code.",
            "DataEngineer must read only analytic_input.csv; the raw data file is not available to its code.",
        ),
        (
            "no model-generated data preparation was accepted. The ",
            "no model-generated data preparation was accepted. The raw CSV is not available to the DataEngineer (",
            "no model-generated data preparation was accepted. The raw data file is not available to the DataEngineer (",
        ),
    )
    hw_words = dt.raw_file_words("hsls09_public")
    gen_words = dt.raw_file_words("gen_demo")
    for anchor, expected_hw, expected_gen in site_checks:
        matching = [
            parts
            for parts in chains
            if any(
                isinstance(p, ast.Constant)
                and isinstance(p.value, str)
                and anchor in p.value
                for p in parts
            )
        ]
        assert len(matching) == 1, "expected 1 site matching: " + anchor
        parts = matching[0]
        assert any(_is_raw_file_words_call(p) for p in parts), (
            "site does not call self._raw_file_words(): " + anchor
        )
        rendered_hw = _render_add_chain(parts, hw_words)
        rendered_gen = _render_add_chain(parts, gen_words)
        assert expected_hw in rendered_hw
        assert expected_gen in rendered_gen
        assert "raw CSV" not in rendered_gen


def test_data_engineer_run_extraction_failed_and_oom_paths_behavioural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise DataEngineer.run() on a stand-in (no LLM, no Docker) for all
    non-message raw-file sites, ctx.log (S3), and classifier dataset_name hand-off
    (both oom_killed=True and stderr MemoryError fallback)."""
    import src.data_extraction as data_extraction

    def fail_extract(**_kwargs: Any) -> Any:
        raise RuntimeError("simulated extraction boom")

    monkeypatch.setattr(data_extraction, "extract_analytic_input", fail_extract)

    def run_for(
        dataset_name: Any,
        sub: str,
        *,
        exec_outcome: dict[str, Any],
    ) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
        run_dir = tmp_path / sub
        run_dir.mkdir(parents=True, exist_ok=True)
        de = object.__new__(DataEngineer)
        de.agent_name = "data_engineer"
        de.ctx = SimpleNamespace(
            dataset_name=dataset_name,
            raw_data_path="",
            output_dir=str(run_dir),
            research_spec=None,
            locked_research_spec=None,
            run_registry=None,
            log=[],
            errors=[],
        )
        prompts_seen: list[str] = []
        bt = chr(96) * 3
        dummy_reply = bt + "python\npass\n" + bt + "\n" + bt + "json\n{}\n" + bt

        def fake_call_llm(prompt: str, **_kwargs: Any) -> str:
            prompts_seen.append(prompt)
            return dummy_reply

        def fake_execute_code(_code: str, **_kwargs: Any) -> dict[str, Any]:
            return dict(exec_outcome)

        de.load_registry = lambda: {}  # type: ignore[method-assign]
        de.call_llm = fake_call_llm  # type: ignore[method-assign]
        de.execute_code = fake_execute_code  # type: ignore[method-assign]
        spec = {"task_type": "prediction", "outcome": {"variable": "passed"}, "predictors": ["score"]}
        report = de.run(research_spec=spec)
        norm = lambda text: text.replace(str(run_dir), "<RUN_DIR>")
        return (
            [norm(e) for e in de.ctx.errors],
            [norm(entry["message"]) for entry in de.ctx.log],
            [norm(p) for p in prompts_seen],
            report,
        )

    oom_exec = {
        "returncode": 137,
        "exit_code": 137,
        "oom_killed": True,
        "timed_out": False,
        "stderr": "",
        "stdout": "",
    }
    none_errors, none_log, none_prompts, none_report = run_for(
        None, "run_none", exec_outcome=oom_exec
    )
    for name in HAND_WRITTEN_DATASETS:
        hw_errors, hw_log, hw_prompts, hw_report = run_for(
            name, "run_" + name, exec_outcome=oom_exec
        )
        assert hw_errors == none_errors, name
        assert hw_log == none_log, name
        assert hw_prompts == none_prompts, name
        assert hw_report["warnings"] == none_report["warnings"], name

    assert any("must not fall back to the raw CSV (I32)" in e for e in none_errors)
    assert any("-- raw-CSV fallback is disabled (I32)" in m for m in none_log)
    assert len(none_prompts) >= 2
    assert "Do NOT attempt to read the raw CSV and do not fabricate data." in none_prompts[0]
    assert "avoid materialising the raw CSV" in none_prompts[1]
    assert any(
        "DataEngineer must read only analytic_input.csv; the raw CSV is not available to its code."
        in w
        for w in none_report["warnings"]
    )
    assert any(
        "The raw CSV is not available to the DataEngineer (I32)." in w
        for w in none_report["warnings"]
    )

    gen_errors, gen_log, gen_prompts, gen_report = run_for(
        "gen_demo", "run_gen", exec_outcome=oom_exec
    )
    assert any("must not fall back to the raw data file (I32)" in e for e in gen_errors)
    assert not any("raw CSV" in e for e in gen_errors)
    assert any("-- raw-data-file fallback is disabled (I32)" in m for m in gen_log)
    assert not any("raw-CSV" in m or "raw CSV" in m for m in gen_log)
    assert len(gen_prompts) >= 2
    assert "Do NOT attempt to read the raw data file and do not fabricate data." in gen_prompts[0]
    assert "avoid materialising the raw data file" in gen_prompts[1]
    assert not any("raw CSV" in p for p in gen_prompts)
    assert any(
        "DataEngineer must read only analytic_input.csv; the raw data file is not available to its code."
        in w
        for w in gen_report["warnings"]
    )
    assert any(
        "The raw data file is not available to the DataEngineer (I32)." in w
        for w in gen_report["warnings"]
    )
    assert not any("raw CSV" in w for w in gen_report["warnings"])

    # Also exercise the stderr MemoryError fallback path through DataEngineer.run().
    mem_exec = {
        "returncode": 1,
        "exit_code": 1,
        "oom_killed": False,
        "timed_out": False,
        "stderr": "MemoryError: unable to allocate array",
        "stdout": "",
    }
    _e_hw, _l_hw, mem_prompts_hw, _r_hw = run_for(
        "hsls09_public", "run_mem_hw", exec_outcome=mem_exec
    )
    _e_gen, _l_gen, mem_prompts_gen, _r_gen = run_for(
        "gen_demo", "run_mem_gen", exec_outcome=mem_exec
    )
    assert len(mem_prompts_hw) >= 2 and "avoid materialising the raw CSV" in mem_prompts_hw[1]
    assert len(mem_prompts_gen) >= 2 and "avoid materialising the raw data file" in mem_prompts_gen[1]
    assert not any("raw CSV" in p for p in mem_prompts_gen)
