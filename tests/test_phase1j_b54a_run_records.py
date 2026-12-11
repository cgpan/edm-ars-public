"""Batch 54a: the four records of a run that holds a registry of its own (R1).

``checkpoint.json``, ``run_environment.json``, ``run_status.json``'s
provenance and ``data_manifest.json`` name the run registry (its record, or
its sha256 in the manifest) only when the run holds one, read from
``ctx.run_registry`` (the note's point 6). A run without one writes the same
keys, in the same order, as before; those keys are pinned here.
``Orchestrator._load_checkpoint`` restores the context field only; neither it
nor ``Orchestrator.__init__`` sets the active registry (point 4).

Synthetic registries only, named ``gen_...``, in temporary folders. Every
model call is replaced by one that raises, and no stage that calls a model is
run.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml

from src import registry_resolver as rr
from src.context import PipelineContext, PipelineState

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


#: The checkpoint's keys, in their order, for a run without a run registry
#: (PipelineContext.to_dict at b121; the 34 keys the survey counted).
CHECKPOINT_KEYS = [
    "schema_version", "timestamp", "dataset_name", "raw_data_path", "output_dir",
    "task_type", "max_revision_cycles", "current_state", "completed_stages",
    "revision_cycle", "locked_research_spec", "locked_research_spec_path",
    "research_spec", "literature_context", "retrieved_literature", "data_report",
    "results_object", "review_report", "paper_text", "paper_outline",
    "review_gate_result", "latex_repair", "writer_stage_latex", "pdf_integrity",
    "environment_missing", "unknown_key_rewrites", "deleted_sentences",
    "unknown_primary_claims", "truncation_records", "swallowed_host_errors",
    "primary_analysis_failed", "errors", "log", "run_start_time",
]

#: run_status.json's provenance keys, in their order, without a run registry.
PROVENANCE_KEYS = [
    "git_sha", "image", "image_digest", "locked_spec_sha256", "spec_sha256",
    "locked_spec_path", "research_spec_sha256", "detector_sha256",
    "detector_freeze", "style_detector",
]

#: run_environment.json's keys, in their order, without a run registry.
ENVIRONMENT_KEYS = ["schema", "checked", "r_runtime", "image", "python", "latex", "r"]

REGISTRY: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "demo.csv",
    "levels": {"student": 40},
    "survey_design": {"replicate_weights": {"available": False}},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary"}],
        "predictors": {"background": [{"name": "score", "type": "continuous"}]},
    },
}


def run_folder(tmp_path: Path, name: str = "run") -> tuple[Path, dict]:
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    data = yaml.safe_dump(REGISTRY, sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    record = {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(data).hexdigest(),
        "source": str(tmp_path / "given.yaml"),
    }
    return folder, record


def no_model_call(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("batch 54a's tests make no model call")


@pytest.fixture()
def host(tmp_path: Path, monkeypatch):
    """The project's config with the cross-run memory off; placeholders for keys."""
    from src.agents.base import BaseAgent
    from src.config import load_config
    from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
    from src.orchestrator import Orchestrator

    for name in KEY_VARIABLES:
        monkeypatch.setenv(name, PLACEHOLDER)
    monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
    monkeypatch.setattr(BaseAgent, "call_llm", no_model_call)
    monkeypatch.setattr(Orchestrator, "run", no_model_call)
    config = load_config(str(ROOT / "config.yaml"))
    config["findings_memory"]["enabled"] = False
    config["paths"]["raw_data"] = str(tmp_path / "raw")
    return config


def build(config: dict, ctx: PipelineContext) -> Any:
    from src.orchestrator import Orchestrator

    orch = Orchestrator(ctx, config, config_path="")
    orch.findings_memory = None
    return orch


class TestTheCheckpoint:
    def test_a_run_without_one_writes_the_same_keys_in_the_same_order(self) -> None:
        ctx = PipelineContext(dataset_name="els_2002", raw_data_path="", output_dir="out")
        assert ctx.run_registry is None
        assert list(ctx.to_dict()) == CHECKPOINT_KEYS
        ctx.run_registry = {}
        assert list(ctx.to_dict()) == CHECKPOINT_KEYS

    def test_a_run_with_one_writes_its_record_last(self) -> None:
        record = {"path": "registry.yaml", "sha256": "ab" * 32, "source": "/given.yaml"}
        ctx = PipelineContext(dataset_name="gen_demo", raw_data_path="", output_dir="out", run_registry=record)
        data = ctx.to_dict()
        assert list(data) == CHECKPOINT_KEYS + ["run_registry"]
        assert data["run_registry"] == record
        assert PipelineContext.from_dict(data).run_registry == record

    def test_an_old_checkpoint_restores_none(self) -> None:
        data = PipelineContext(dataset_name="els_2002", raw_data_path="", output_dir="out").to_dict()
        assert "run_registry" not in data
        assert PipelineContext.from_dict(data).run_registry is None


class TestProvenanceAndEnvironment:
    def test_the_provenance_keys_without_one(self) -> None:
        from src.provenance import build_provenance

        assert list(build_provenance({})) == PROVENANCE_KEYS
        assert list(build_provenance({}, run_registry=None)) == PROVENANCE_KEYS
        assert list(build_provenance({}, run_registry={})) == PROVENANCE_KEYS

    def test_the_provenance_names_the_run_registry_when_there_is_one(self) -> None:
        from src.orchestrator import run_provenance

        record = {"path": "registry.yaml", "sha256": "ab" * 32, "source": "/given.yaml"}
        ctx = SimpleNamespace(locked_research_spec=None, research_spec=None, locked_research_spec_path=None, run_registry=record)
        provenance = run_provenance({}, ctx)
        assert list(provenance) == PROVENANCE_KEYS + ["run_registry"]
        assert provenance["run_registry"] == record
        ctx.run_registry = None
        assert list(run_provenance({}, ctx)) == PROVENANCE_KEYS

    def test_both_status_writers_take_the_provenance_from_the_context(self) -> None:
        from src import orchestrator

        source = inspect.getsource(orchestrator)
        assert source.count("build_provenance(") == 1
        assert source.count('status["provenance"] = run_provenance(self.config, self.ctx)') == 2
        assert "run_registry=getattr(ctx, \"run_registry\", None)" in inspect.getsource(orchestrator.run_provenance)

    def test_the_environment_record_without_and_with_one(self, tmp_path: Path) -> None:
        from src.orchestrator import write_run_environment_record

        preflight = {"checked": {"python": {"version": "3.12.0"}}}
        path = write_run_environment_record(str(tmp_path), preflight)
        assert list(json.loads(Path(path).read_text(encoding="utf-8"))) == ENVIRONMENT_KEYS
        record = {"path": "registry.yaml", "sha256": "ab" * 32, "source": "/given.yaml"}
        path = write_run_environment_record(str(tmp_path), preflight, run_registry=record)
        written = json.loads(Path(path).read_text(encoding="utf-8"))
        assert list(written) == ENVIRONMENT_KEYS + ["run_registry"]
        assert written["run_registry"] == record

    def test_the_run_passes_the_context_record_to_the_environment_record(self) -> None:
        from src.orchestrator import Orchestrator

        source = inspect.getsource(Orchestrator.run)
        assert 'run_registry=getattr(self.ctx, "run_registry", None)' in source


class TestTheManifest:
    def _extract(self, tmp_path: Path, run_registry: Any) -> dict:
        from src.data_extraction import extract_analytic_input
        from src.dataset_adapter import GeneratedDatasetAdapter

        tmp_path.mkdir(parents=True, exist_ok=True)
        raw = tmp_path / "demo.csv"
        pd.DataFrame({"passed": [0, 1, 1, 0], "score": [1.5, 2.0, 3.5, 4.0], "other": [1, 2, 3, 4]}).to_csv(raw, index=False)
        result = extract_analytic_input(
            dataset_name="gen_demo",
            raw_path=str(raw),
            spec={"outcome_variable": "passed", "predictor_set": ["score"]},
            registry=copy.deepcopy(REGISTRY),
            output_dir=str(tmp_path / ("with" if run_registry else "without")),
            adapter=GeneratedDatasetAdapter(REGISTRY, "ab" * 32),
            run_registry=run_registry,
        )
        return json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))

    def test_the_manifest_names_the_registry_only_when_there_is_one(self, tmp_path: Path) -> None:
        record = {"path": "registry.yaml", "sha256": "cd" * 32, "source": "/given.yaml"}
        without = self._extract(tmp_path, None)
        with_one = self._extract(tmp_path, record)
        assert "registry_sha256" not in without
        assert with_one["registry_sha256"] == "cd" * 32
        expected = list(without)
        expected.insert(expected.index("created") + 1, "registry_sha256")
        assert list(with_one) == expected
        assert "registry_sha256" not in self._extract(tmp_path / "empty", {})


class TestTheOrchestrator:
    def test_it_saves_the_record_and_never_sets_the_active_registry(self, tmp_path: Path, host: dict) -> None:
        from src.dataset_adapter import GeneratedDatasetAdapter

        folder, record = run_folder(tmp_path)
        with rr.activated(folder, record) as current:
            ctx = PipelineContext(
                dataset_name="gen_demo",
                raw_data_path="",
                output_dir=str(folder),
                run_registry=dict(record),
            )
            orch = build(host, ctx)
            assert rr.active() is current
            assert type(orch.dataset_adapter) is GeneratedDatasetAdapter
            assert orch.data_engineer.dataset_adapter is orch.dataset_adapter
            orch._save_checkpoint()
            saved = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
            assert saved["run_registry"] == record
            assert list(saved) == CHECKPOINT_KEYS + ["run_registry"]

            resumed = build(host, PipelineContext(dataset_name="gen_demo", raw_data_path="", output_dir=str(folder)))
            assert resumed.ctx.run_registry == record
            assert rr.active() is current
        assert rr.active() is None

    def test_a_checkpoint_with_a_record_sets_nothing_active(self, tmp_path: Path, host: dict) -> None:
        folder, record = run_folder(tmp_path)
        checkpoint = PipelineContext(dataset_name="gen_demo", raw_data_path="", output_dir=str(folder), run_registry=record).to_dict()
        checkpoint["current_state"] = PipelineState.ANALYZING.value
        (folder / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
        orch = build(host, PipelineContext(dataset_name="els_2002", raw_data_path="", output_dir=str(folder)))
        assert orch.ctx.run_registry == record
        assert rr.active() is None

    def test_a_run_without_one_saves_the_same_keys(self, tmp_path: Path, host: dict) -> None:
        folder = tmp_path / "plain"
        orch = build(host, PipelineContext(dataset_name="els_2002", raw_data_path="", output_dir=str(folder)))
        assert orch.ctx.run_registry is None
        orch._save_checkpoint()
        saved = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
        assert list(saved) == CHECKPOINT_KEYS

    def test_the_terminal_status_carries_the_record(self, tmp_path: Path, host: dict) -> None:
        host["sandbox"]["image"] = ""
        folder, record = run_folder(tmp_path)
        with rr.activated(folder, record):
            ctx = PipelineContext(dataset_name="gen_demo", raw_data_path="", output_dir=str(folder), run_registry=dict(record))
            orch = build(host, ctx)
            orch.ctx.current_state = PipelineState.ABORTED
            orch._ensure_terminal_run_status()
        status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
        assert status["provenance"]["run_registry"] == record

    def test_the_data_stage_hands_the_record_to_the_extractor(self, tmp_path: Path, host: dict, monkeypatch) -> None:
        from src import data_extraction

        class Stop(BaseException):
            pass

        seen: dict[str, Any] = {}

        def capture(**kwargs: Any) -> Any:
            seen.update(kwargs)
            raise Stop()

        monkeypatch.setattr(data_extraction, "extract_analytic_input", capture)
        folder, record = run_folder(tmp_path)
        spec = {"task_type": "prediction", "outcome_variable": "passed", "predictor_set": [{"variable": "score"}]}
        with rr.activated(folder, record):
            ctx = PipelineContext(dataset_name="gen_demo", raw_data_path="", output_dir=str(folder), run_registry=dict(record))
            orch = build(host, ctx)
            orch.data_engineer.load_registry = lambda: copy.deepcopy(REGISTRY)
            with pytest.raises(Stop):
                orch.data_engineer.run(research_spec=spec)
        assert seen["run_registry"] == record
        assert seen["dataset_name"] == "gen_demo"
