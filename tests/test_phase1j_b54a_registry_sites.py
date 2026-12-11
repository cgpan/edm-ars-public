"""Batch 54a: sites 1 to 3 ask the resolver first (R2; the note's points 1, 4 and 11).

Site 1 is ``BaseAgent.load_registry``, site 2 ``src.main._load_registry_for_dataset``
and site 3 ``src.orchestrator.stage0_preflight_report``. While a run registry
is active each takes a fresh parse of the checked bytes from the resolver and
keeps its own handling of the parsed file (sites 1 and 2 make it canonical,
site 3 nothing); a hand-written file of the same name is never read. With none
active, each runs its present code. A site that knows its folder refuses a
registry of another folder, and a refusal at the preflight is a recorded stop,
not a preflight without a registry.

Synthetic registries only, named ``gen_...``, in temporary folders. Every
model call is replaced by one that raises, and no stage that calls a model is
run.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import item_tables
from src import registry_resolver as rr
from src.agents.base import BaseAgent
from src.context import PipelineContext, PipelineState
from src.main import _load_registry_for_dataset
from src.orchestrator import stage0_preflight_report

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

#: A hand-written file under the same name, which no site may read while the
#: run registry is active.
DECOY = {"name": "gen_demo", "variables": {"outcomes": [{"name": "decoy"}]}}

PLAIN = {"name": "plainset", "variables": {"outcomes": [{"name": "plain_outcome"}]}}


@pytest.fixture()
def folders(tmp_path: Path) -> SimpleNamespace:
    run = tmp_path / "run"
    run.mkdir()
    data = yaml.safe_dump(REGISTRY, sort_keys=False).encode("utf-8")
    (run / "registry.yaml").write_bytes(data)
    record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest(), "source": "given.yaml"}
    hand = tmp_path / "hand"
    (hand / "datasets").mkdir(parents=True)
    (hand / "datasets" / "gen_demo.yaml").write_text(yaml.safe_dump(DECOY), encoding="utf-8")
    (hand / "datasets" / "plainset.yaml").write_text(yaml.safe_dump(PLAIN), encoding="utf-8")
    other = tmp_path / "other_run"
    other.mkdir()
    return SimpleNamespace(run=run, record=record, hand=hand, other=other)


@pytest.fixture()
def marked(monkeypatch):
    """canonical_registry marks what it handled, to show a site keeps its own handling."""

    def mark(registry: Any) -> dict:
        result = dict(registry)
        result["made_canonical"] = True
        return result

    monkeypatch.setattr(item_tables, "canonical_registry", mark)


def agent(ctx: Any, hand: Path) -> SimpleNamespace:
    return SimpleNamespace(ctx=ctx, config={"paths": {"data_registry": str(hand)}})


def ctx_for(folder: Path, record: Any, dataset: str = "gen_demo") -> SimpleNamespace:
    return SimpleNamespace(output_dir=str(folder), run_registry=record, dataset_name=dataset)


class TestSiteOne:
    def test_it_reads_the_run_registry_and_keeps_its_own_handling(self, folders, marked) -> None:
        with rr.activated(folders.run, folders.record):
            got = BaseAgent.load_registry(agent(ctx_for(folders.run, dict(folders.record)), folders.hand))
        assert got == dict(REGISTRY, made_canonical=True)

    def test_with_none_active_it_reads_the_hand_written_file(self, folders, marked) -> None:
        got = BaseAgent.load_registry(agent(ctx_for(folders.run, None, "plainset"), folders.hand))
        assert got == dict(PLAIN, made_canonical=True)
        with pytest.raises(FileNotFoundError):
            BaseAgent.load_registry(agent(ctx_for(folders.run, None, "nothing_here"), folders.hand))

    def test_a_registry_of_another_folder_is_refused(self, folders) -> None:
        with rr.activated(folders.run, folders.record):
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                BaseAgent.load_registry(agent(ctx_for(folders.other, dict(folders.record)), folders.hand))

    def test_a_context_that_disagrees_is_refused(self, folders) -> None:
        with pytest.raises(rr.RunRegistryError, match="none is active"):
            BaseAgent.load_registry(agent(ctx_for(folders.run, dict(folders.record)), folders.hand))
        with rr.activated(folders.run, folders.record):
            with pytest.raises(rr.RunRegistryError, match="disagree"):
                BaseAgent.load_registry(agent(ctx_for(folders.run, None), folders.hand))


class TestSiteTwo:
    def test_it_reads_the_run_registry_for_its_own_name(self, folders, marked) -> None:
        with rr.activated(folders.run, folders.record):
            got = _load_registry_for_dataset("gen_demo", registry_dir=str(folders.hand))
            assert got == dict(REGISTRY, made_canonical=True)
            with pytest.raises(rr.RunRegistryError, match="reads only its own registry"):
                _load_registry_for_dataset("plainset", registry_dir=str(folders.hand))

    def test_with_none_active_it_reads_the_hand_written_file(self, folders, marked) -> None:
        got = _load_registry_for_dataset("plainset", registry_dir=str(folders.hand))
        assert got == dict(PLAIN, made_canonical=True)
        with pytest.raises(ValueError) as caught:
            _load_registry_for_dataset("nothing_here", registry_dir=str(folders.hand))
        assert str(caught.value).startswith("No registry YAML for dataset 'nothing_here'; looked in [")
        assert type(caught.value) is ValueError

    def test_a_failing_canonical_step_leaves_the_registry_as_parsed(self, folders, monkeypatch) -> None:
        def broken(_registry: Any) -> dict:
            raise RuntimeError("a malformed bank")

        monkeypatch.setattr(item_tables, "canonical_registry", broken)
        assert _load_registry_for_dataset("plainset", registry_dir=str(folders.hand)) == PLAIN
        with rr.activated(folders.run, folders.record):
            assert _load_registry_for_dataset("gen_demo") == REGISTRY


class TestSiteThree:
    @pytest.fixture()
    def seen(self, monkeypatch) -> dict:
        from src import preflight

        captured: dict[str, Any] = {}

        def capture(config: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            captured["called"] = True
            return SimpleNamespace(ok=True)

        monkeypatch.setattr(preflight, "run_preflight", capture)
        return captured

    def _config(self, folders: Any) -> dict:
        return {"paths": {"data_registry": str(folders.hand)}, "sandbox": {"enabled": False}}

    def test_it_takes_the_run_registry_as_parsed_with_no_handling(self, folders, seen, marked) -> None:
        with rr.activated(folders.run, folders.record):
            (folders.run / "registry.yaml").unlink()
            stage0_preflight_report(self._config(folders), ctx_for(folders.run, dict(folders.record)))
        assert seen["registry"] == REGISTRY

    def test_with_none_active_it_reads_the_hand_written_file(self, folders, seen) -> None:
        stage0_preflight_report(self._config(folders), ctx_for(folders.run, None, "plainset"))
        assert seen["registry"] == PLAIN

    def test_a_refusal_is_raised_not_turned_into_no_registry(self, folders, seen) -> None:
        with rr.activated(folders.run, folders.record):
            with pytest.raises(rr.RunRegistryError, match="another run is never read"):
                stage0_preflight_report(self._config(folders), ctx_for(folders.other, dict(folders.record)))
        assert "called" not in seen

    def test_the_run_stops_with_its_reason_at_a_refused_preflight(self, folders, monkeypatch) -> None:
        from src.config import load_config
        from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
        from src.orchestrator import Orchestrator

        class MustNotRun(BaseException):
            pass

        def must_not_run(*_args: Any, **_kwargs: Any) -> Any:
            raise MustNotRun("the stages ran after a refused preflight")

        def no_model_call(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("batch 54a's tests make no model call")

        for name in KEY_VARIABLES:
            monkeypatch.setenv(name, PLACEHOLDER)
        monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
        monkeypatch.setattr(BaseAgent, "call_llm", no_model_call)
        monkeypatch.setattr(Orchestrator, "_run_state_machine", must_not_run)
        config = load_config(str(ROOT / "config.yaml"))
        config["findings_memory"]["enabled"] = False
        config["paths"]["raw_data"] = str(folders.run.parent / "raw")
        with rr.activated(folders.run, folders.record):
            ctx = PipelineContext(
                dataset_name="gen_demo",
                raw_data_path="",
                output_dir=str(folders.run),
                run_registry=dict(folders.record),
            )
            orch = Orchestrator(ctx, config, config_path="")
            orch.findings_memory = None
            orch.ctx.run_registry = dict(folders.record, sha256="0" * 64)
            result = orch.run()
        assert result.current_state == PipelineState.ABORTED
        assert result.terminal_reason.startswith("run registry refused at the preflight: ")
        assert "disagree" in result.terminal_reason
        assert not (folders.run / "run_environment.json").exists()


def raising(exc: BaseException) -> Any:
    def raise_it(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    return raise_it


class TestTheHandlersLetARefusalGoUp:
    """Rule 4 after 54a's diff review: the three handlers that catch site 1's errors."""

    def test_the_seed_queries_let_it_go_up(self) -> None:
        from src.agents.problem_formulator import ProblemFormulator

        with pytest.raises(rr.RunRegistryError):
            ProblemFormulator._seed_queries(SimpleNamespace(load_registry=raising(rr.RunRegistryError("refused"))))
        assert ProblemFormulator._seed_queries(SimpleNamespace(load_registry=raising(OSError("gone")))) == []
        seeded = SimpleNamespace(load_registry=lambda: {"seed_queries": ["one", " ", "two", "three"]})
        assert ProblemFormulator._seed_queries(seeded) == ["one", "two"]

    def test_the_writer_stage_names_let_it_go_up(self) -> None:
        from src.orchestrator import Orchestrator

        def host(load: Any) -> SimpleNamespace:
            return SimpleNamespace(data_engineer=SimpleNamespace(load_registry=load))

        with pytest.raises(rr.RunRegistryError):
            Orchestrator._writer_stage_registry_variables(host(raising(rr.RunRegistryError("refused"))))
        assert Orchestrator._writer_stage_registry_variables(host(raising(FileNotFoundError("gone")))) == []
        listed = {"variables": [{"name": "score"}, {"name": ""}, "plain", {"name": "passed"}]}
        assert Orchestrator._writer_stage_registry_variables(host(lambda: listed)) == ["score", "passed"]
        # This line pins a KNOWN DEFECT, not the intended behaviour (the note's top block
        # "After the second look at 54a", point 6): the block reads registry["variables"]
        # as a list, while every registry holds a mapping, so it never gives a name, and
        # the \varname{} backstop (latex_repair.wrap_variable_names) has never run. A
        # repair changes the Writer stage's output and needs its own batch and decision.
        assert Orchestrator._writer_stage_registry_variables(host(lambda: {"variables": {"outcomes": []}})) == []
        assert "self._writer_stage_registry_variables()" in inspect.getsource(Orchestrator._run_writing)

    def test_the_check_after_the_data_stage_lets_it_go_up(self, folders, monkeypatch) -> None:
        from src import orchestrator as orchestrator_module
        from src.config import load_config
        from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
        from src.orchestrator import Orchestrator, _HostCheckAbort

        for name in KEY_VARIABLES:
            monkeypatch.setenv(name, PLACEHOLDER)
        monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
        monkeypatch.setattr(BaseAgent, "call_llm", raising(RuntimeError("batch 54a's tests make no model call")))
        monkeypatch.setattr(orchestrator_module, "design_files_fault", lambda _folder: None)
        monkeypatch.setattr(orchestrator_module, "repair_dummied_treatment", lambda _folder, _spec: None)
        monkeypatch.setattr(orchestrator_module, "assert_causal_soo_data_contract", lambda _path, _spec: None)
        config = load_config(str(ROOT / "config.yaml"))
        config["findings_memory"]["enabled"] = False
        config["paths"]["raw_data"] = str(folders.run.parent / "raw")
        with rr.activated(folders.run, folders.record):
            ctx = PipelineContext(
                dataset_name="gen_demo",
                raw_data_path="",
                output_dir=str(folders.run),
                task_type="causal_soo",
                run_registry=dict(folders.record),
            )
            orch = Orchestrator(ctx, config, config_path="")
            orch.findings_memory = None
            orch.ctx.research_spec = {"task_type": "causal_soo", "treatment": {"variable": "score"}, "outcome": "passed"}
            orch.data_engineer.load_registry = raising(rr.RunRegistryError("a registry of another run is never read"))
            with pytest.raises(_HostCheckAbort) as caught:
                orch._run_post_de_preflight()
        assert "RunRegistryError" in str(caught.value)
        assert orch.ctx.swallowed_host_errors == []
