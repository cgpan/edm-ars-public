"""Batch 54a: ``src.main --run-registry`` and its order (the note's points 2, 3 and 7).

With ``--run-registry`` the entry point (a) reads and checks the given file
before the run folder is chosen, (b) chooses the folder, (c) at a resume
checks the checkpoint's record against both files and copies nothing, (d) at a
fresh start copies the checked file to the folder's ``registry.yaml`` (never
over one), (e) activates it, (f) loads the locked spec and (g) goes on as
without one. The run's dataset is the registry's name: ``--dataset`` and the
spec's ``dataset`` may repeat it and may not differ. Without
``--run-registry`` the order is exactly as before, and a checkpoint that
records a run registry is not resumed without one (R4.3).

Every call of ``main()`` here stops before ``orchestrator.run()``: a dry run or
a refusal. Every model call is replaced by one that raises, and so is
``Orchestrator.run``. The config's raw-data and output folders are temporary,
and the cross-run memory is off. Synthetic registries only, named ``gen_...``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import main as entry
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


REGISTRY: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "gen_demo/demo.csv",
    "levels": {"student": 40},
    "temporal_order": ["start", "end"],
    "survey_design": {"replicate_weights": {"available": False}},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary", "wave": "end"}],
        "predictors": {"background": [{"name": "score", "type": "continuous", "wave": "start"}]},
    },
}


def no_model_call(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("batch 54a's tests make no model call")


class Harness:
    def __init__(self, tmp_path: Path, monkeypatch: Any) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.raw = tmp_path / "raw"
        self.raw.mkdir()
        config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        config["paths"]["raw_data"] = str(self.raw)
        config["paths"]["output_base"] = str(tmp_path / "out")
        config["findings_memory"]["enabled"] = False
        self.config = tmp_path / "config.yaml"
        self.config.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.run_dir = tmp_path / "out" / "run"
        self.built: list[dict] = []
        self.spec_loads: list[Any] = []

    def given(self, content: Any = None, name: str = "given_registry.yaml") -> Path:
        path = self.tmp / "given" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(REGISTRY if content is None else content, sort_keys=False), encoding="utf-8")
        return path

    def spec(self, **fields: Any) -> Path:
        content = {
            "task_type": "prediction",
            "research_question": "Does the score predict passing?",
            "outcome_variable": "passed",
            "outcome_type": "binary",
            "predictor_set": [{"variable": "score", "wave": "start"}],
        }
        content.update(fields)
        path = self.tmp / "spec.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    def main(self, *args: str, output_dir: bool = True) -> int:
        folder = ["--output-dir", str(self.run_dir)] if output_dir else []
        self.monkeypatch.setattr(sys, "argv", ["edm-ars", "--dry-run", "--config", str(self.config), *folder, *args])
        return entry.main()

    def set_paths(self, **paths: str) -> None:
        config = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        config["paths"].update(paths)
        self.config.write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture()
def harness(tmp_path: Path, monkeypatch) -> Harness:
    from src.agents.base import BaseAgent
    from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
    from src.orchestrator import Orchestrator

    for name in KEY_VARIABLES:
        monkeypatch.setenv(name, PLACEHOLDER)
    monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
    monkeypatch.setattr(BaseAgent, "call_llm", no_model_call)
    monkeypatch.setattr(Orchestrator, "run", no_model_call)
    h = Harness(tmp_path, monkeypatch)

    def recording(ctx: Any, config: dict, config_path: str = "config.yaml") -> Any:
        orch = Orchestrator(ctx, config, config_path=config_path)
        orch.findings_memory = None
        h.built.append(
            {
                "active": rr.active(),
                "run_registry": copy.deepcopy(ctx.run_registry),
                "dataset": ctx.dataset_name,
                "output_dir": ctx.output_dir,
                "raw_data_path": ctx.raw_data_path,
                "adapter": type(orch.dataset_adapter).__name__,
            }
        )
        return orch

    real_spec_loader = entry.load_locked_research_spec

    def spec_loader(*args: Any, **kwargs: Any) -> Any:
        h.spec_loads.append({"active": rr.active(), "kwargs": dict(kwargs)})
        return real_spec_loader(*args, **kwargs)

    monkeypatch.setattr(entry, "Orchestrator", recording)
    monkeypatch.setattr(entry, "load_locked_research_spec", spec_loader)
    return h


def summary(output: str, label: str) -> str:
    for line in output.splitlines():
        if line.strip().startswith(label + ":"):
            return line.split(":", 1)[1].strip()
    raise AssertionError("no '" + label + "' line in:\n" + output[-2000:])


class TestAFreshStart:
    def test_the_registry_is_copied_hashed_and_active_for_the_run(self, harness: Harness, capsys) -> None:
        given = harness.given()
        assert harness.main("--run-registry", str(given)) == 0
        copied = (harness.run_dir / "registry.yaml").read_bytes()
        assert copied == given.read_bytes()
        digest = hashlib.sha256(copied).hexdigest()
        (built,) = harness.built
        assert built["active"] is not None and built["active"].sha256 == digest
        assert built["active"].run_dir == os.path.realpath(harness.run_dir)
        assert built["run_registry"] == {"path": "registry.yaml", "sha256": digest, "source": str(given)}
        assert built["dataset"] == "gen_demo"
        assert built["adapter"] == "GeneratedDatasetAdapter"
        assert built["raw_data_path"] == str(harness.raw / "gen_demo" / "demo.csv")
        out = capsys.readouterr().out
        assert summary(out, "dataset") == "gen_demo"
        assert summary(out, "run_registry") == "registry.yaml sha256 " + digest
        assert rr.active() is None

    def test_a_dataset_flag_may_repeat_the_name(self, harness: Harness) -> None:
        assert harness.main("--run-registry", str(harness.given()), "--dataset", "gen_demo") == 0
        assert harness.built[0]["dataset"] == "gen_demo"

    def test_a_dataset_flag_that_differs_is_refused_before_the_folder(self, harness: Harness) -> None:
        for other in ("els_2002", "gen_other"):
            with pytest.raises(SystemExit) as caught:
                harness.main("--run-registry", str(harness.given()), "--dataset", other)
            message = str(caught.value)
            assert "'gen_demo'" in message and repr(other) in message
            assert message.endswith("No API call has been made.")
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()), "--dataset", "")
        assert "given with no name" in str(caught.value)
        assert not harness.run_dir.exists()
        assert harness.built == []

    def test_a_bad_registry_is_refused_before_the_folder_is_chosen(self, harness: Harness) -> None:
        bad = copy.deepcopy(REGISTRY)
        bad["data_file"] = "../../outside.csv"
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given(bad)))
        assert "is not inside the data folder" in str(caught.value)
        assert str(caught.value).endswith("No API call has been made.")
        assert not harness.run_dir.exists()
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.tmp / "absent.yaml"))
        assert "is not there" in str(caught.value)
        assert not harness.run_dir.exists()
        assert harness.built == []

    def test_a_folder_that_holds_a_registry_is_refused_and_kept(self, harness: Harness) -> None:
        harness.run_dir.mkdir(parents=True)
        (harness.run_dir / "registry.yaml").write_text("name: gen_earlier\n", encoding="utf-8")
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()))
        assert "already holds registry.yaml" in str(caught.value)
        assert (harness.run_dir / "registry.yaml").read_text(encoding="utf-8") == "name: gen_earlier\n"
        page = (harness.run_dir / "run_outcome.md").read_text(encoding="utf-8")
        assert "This start was refused; nothing ran." in page
        assert "already holds registry.yaml" in page
        assert harness.built == []

    def test_a_source_that_is_the_folder_file_is_refused(self, harness: Harness) -> None:
        harness.run_dir.mkdir(parents=True)
        source = harness.run_dir / "registry.yaml"
        source.write_text(yaml.safe_dump(REGISTRY, sort_keys=False), encoding="utf-8")
        before = source.read_bytes()
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(source))
        assert "is this run folder's own registry.yaml" in str(caught.value)
        assert source.read_bytes() == before

    def test_a_folder_with_an_earlier_status_gets_no_page(self, harness: Harness) -> None:
        harness.run_dir.mkdir(parents=True)
        (harness.run_dir / "registry.yaml").write_text("name: gen_earlier\n", encoding="utf-8")
        (harness.run_dir / "run_status.json").write_text("{}", encoding="utf-8")
        with pytest.raises(SystemExit):
            harness.main("--run-registry", str(harness.given()))
        assert not (harness.run_dir / "run_outcome.md").exists()


class TestTheStartAfterTheDiffReview:
    def test_step_b_chooses_the_one_folder_the_run_uses(self, harness: Harness, monkeypatch) -> None:
        from datetime import datetime as real_datetime

        class Ticking:
            calls = 0

            @classmethod
            def now(cls, tz: Any = None) -> Any:
                cls.calls += 1
                return real_datetime(2026, 1, 2, 3, 4, cls.calls)

        monkeypatch.setattr(entry, "datetime", Ticking)
        assert harness.main("--run-registry", str(harness.given()), output_dir=False) == 0
        base = harness.tmp / "out"
        runs = sorted(path.name for path in base.iterdir())
        assert runs == ["run_20260102_030401"]
        assert (base / runs[0] / "registry.yaml").is_file()
        (built,) = harness.built
        assert built["output_dir"] == str(base / runs[0])
        assert built["active"].run_dir == os.path.realpath(base / runs[0])
        assert Ticking.calls == 1

    def test_a_refusal_at_the_activation_entry_writes_the_page(self, harness: Harness) -> None:
        other = harness.tmp / "other_run"
        other.mkdir()
        data = yaml.safe_dump(REGISTRY, sort_keys=False).encode("utf-8")
        (other / "registry.yaml").write_bytes(data)
        record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}
        with rr.activated(other, record) as outer:
            with pytest.raises(SystemExit) as caught:
                harness.main("--run-registry", str(harness.given()))
            assert rr.active() is outer
        message = str(caught.value)
        assert "activations do not nest" in message
        assert message.endswith("No API call has been made.")
        page = (harness.run_dir / "run_outcome.md").read_text(encoding="utf-8")
        assert "This start was refused; nothing ran." in page
        assert "activations do not nest" in page
        assert (harness.run_dir / "registry.yaml").is_file()
        assert harness.built == []

    def test_the_help_claims_no_reader_it_does_not_reach(self, harness: Harness, capsys) -> None:
        with pytest.raises(SystemExit) as caught:
            harness.main("--help")
        assert caught.value.code == 0
        text = "".join(capsys.readouterr().out.split())

        def squeezed(phrase: str) -> str:
            return "".join(phrase.split())

        assert squeezed("read in place of a hand-written registry") not in text
        assert squeezed(
            "The agents' registry reads, the locked spec's check, the preflight and the readers "
            "at VERIFYING (table and figure labels, prose labels, the design-claims check) read it. "
            "For a run with its own registry, the Analyst's message (for every spec but a "
            "difference-in-differences one) holds an unweighted-estimates block in place of the "
            "replicate-weight (BRR) block."
        ) in text
        assert squeezed("Until batch 54c") not in text
        assert squeezed("The run folder may not be in paths.data_registry or paths.raw_data.") in text

    def test_an_install_error_is_refused_with_the_page(self, harness: Harness, monkeypatch) -> None:
        import builtins
        import errno

        harness.run_dir.mkdir(parents=True)
        target = os.path.realpath(harness.run_dir / "registry.yaml")
        real_open = builtins.open

        def full(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, os.PathLike)) and os.path.realpath(file) == target and "x" in mode:
                raise OSError(errno.ENOSPC, "No space left on device", str(file))
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", full)
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()))
        message = str(caught.value)
        assert "cannot be written to" in message
        assert message.endswith("No API call has been made.")
        page = (harness.run_dir / "run_outcome.md").read_text(encoding="utf-8")
        assert "This start was refused; nothing ran." in page
        assert "cannot be written to" in page
        assert harness.built == []


class TestTheRunFolderInADataFolder:
    def test_an_output_dir_in_the_raw_data_folder_is_refused_before_anything_is_written(self, harness: Harness) -> None:
        harness.run_dir = harness.raw / "run"
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()))
        message = str(caught.value)
        assert "paths.raw_data" in message and "or lies inside it" in message
        assert message.endswith("No API call has been made.")
        assert list(harness.raw.iterdir()) == []
        assert harness.built == []

    def test_a_default_folder_in_the_data_registry_is_refused(self, harness: Harness) -> None:
        registries = harness.tmp / "registries"
        harness.set_paths(data_registry=str(registries), output_base=str(registries / "out"))
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()), output_dir=False)
        assert "paths.data_registry" in str(caught.value)
        assert not registries.exists()
        assert harness.built == []

    def test_a_resume_in_a_data_folder_is_refused_too(self, harness: Harness) -> None:
        harness.run_dir = harness.raw / "run"
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()), "--resume")
        assert "paths.raw_data" in str(caught.value)

    def test_without_the_flag_nothing_changes(self, harness: Harness) -> None:
        harness.run_dir = harness.raw / "run"
        assert harness.main("--dataset", "els_2002") == 0
        assert harness.built[0]["dataset"] == "els_2002"


class TestTheLockedSpec:
    def test_the_spec_is_loaded_with_the_registry_active(self, harness: Harness) -> None:
        assert harness.main("--run-registry", str(harness.given()), "--research-spec", str(harness.spec())) == 0
        (load,) = harness.spec_loads
        assert load["active"] is not None and load["active"].name == "gen_demo"
        assert load["kwargs"]["run_registry_name"] == "gen_demo"
        assert harness.built[0]["dataset"] == "gen_demo"

    def test_a_spec_that_repeats_the_name_is_taken(self, harness: Harness) -> None:
        spec = harness.spec(dataset="gen_demo")
        assert harness.main("--run-registry", str(harness.given()), "--research-spec", str(spec)) == 0
        assert harness.built[0]["dataset"] == "gen_demo"

    def test_a_spec_for_another_dataset_is_refused_after_the_copy(self, harness: Harness) -> None:
        spec = harness.spec(dataset="els_2002")
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given()), "--research-spec", str(spec))
        message = str(caught.value)
        assert "'els_2002'" in message and "'gen_demo'" in message
        assert message.endswith("No API call has been made.")
        assert (harness.run_dir / "registry.yaml").is_file()
        page = (harness.run_dir / "run_outcome.md").read_text(encoding="utf-8")
        assert "This start was refused; nothing ran." in page
        assert harness.built == []


class TestAResume:
    def _start(self, harness: Harness) -> tuple[Path, dict]:
        given = harness.given()
        assert harness.main("--run-registry", str(given)) == 0
        record = harness.built[0]["run_registry"]
        checkpoint = {
            "dataset_name": "gen_demo",
            "raw_data_path": str(harness.raw / "gen_demo" / "demo.csv"),
            "output_dir": str(harness.run_dir),
            "task_type": "prediction",
            "current_state": "INITIALIZED",
            "run_registry": record,
        }
        (harness.run_dir / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
        harness.built.clear()
        return given, record

    def test_a_matching_resume_copies_nothing_and_carries_the_record(self, harness: Harness) -> None:
        given, record = self._start(harness)
        before = os.stat(harness.run_dir / "registry.yaml")
        assert harness.main("--run-registry", str(given), "--resume") == 0
        after = os.stat(harness.run_dir / "registry.yaml")
        assert (before.st_mtime_ns, before.st_ino) == (after.st_mtime_ns, after.st_ino)
        (built,) = harness.built
        assert built["run_registry"] == record
        assert built["active"].sha256 == record["sha256"]

    def test_the_same_bytes_from_another_path_resume(self, harness: Harness) -> None:
        given, record = self._start(harness)
        again = harness.given(name="again.yaml")
        assert again.read_bytes() == given.read_bytes()
        assert harness.main("--run-registry", str(again), "--resume") == 0
        assert harness.built[0]["run_registry"] == record

    def test_another_given_file_is_refused(self, harness: Harness) -> None:
        self._start(harness)
        other = copy.deepcopy(REGISTRY)
        other["levels"] = {"student": 41}
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(harness.given(other, "other.yaml")), "--resume")
        assert "is not the one this run started with" in str(caught.value)
        assert harness.built == []

    def test_a_changed_folder_file_is_refused(self, harness: Harness) -> None:
        given, _record = self._start(harness)
        changed = copy.deepcopy(REGISTRY)
        changed["levels"] = {"student": 41}
        (harness.run_dir / "registry.yaml").write_text(yaml.safe_dump(changed), encoding="utf-8")
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(given), "--resume")
        assert "is not the one its checkpoint records" in str(caught.value)
        assert harness.built == []

    def test_a_folder_with_a_registry_and_no_checkpoint_is_refused(self, harness: Harness) -> None:
        given, _record = self._start(harness)
        (harness.run_dir / "checkpoint.json").unlink()
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(given), "--resume")
        assert "Start a new run folder." in str(caught.value)
        assert harness.built == []

    def test_a_checkpoint_without_a_record_is_refused(self, harness: Harness) -> None:
        given, _record = self._start(harness)
        checkpoint = json.loads((harness.run_dir / "checkpoint.json").read_text(encoding="utf-8"))
        del checkpoint["run_registry"]
        (harness.run_dir / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
        with pytest.raises(SystemExit) as caught:
            harness.main("--run-registry", str(given), "--resume")
        assert "records no run registry" in str(caught.value)
        assert harness.built == []

    def test_a_recorded_registry_is_not_resumed_without_the_flag(self, harness: Harness) -> None:
        self._start(harness)
        with pytest.raises(SystemExit) as caught:
            harness.main("--dataset", "els_2002", "--resume")
        message = str(caught.value)
        assert "records a run registry" in message
        assert "--run-registry" in message
        assert message.endswith("No API call has been made.")
        assert harness.built == []


class TestWithoutTheFlag:
    def test_the_order_is_as_before_and_the_resolver_steps_never_run(self, harness: Harness, monkeypatch, capsys) -> None:
        def must_not_run(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("a run without --run-registry reached a run-registry step")

        for name in ("read_given", "install", "check_resume", "activated"):
            monkeypatch.setattr(rr, name, must_not_run)
        assert harness.main("--dataset", "els_2002") == 0
        (built,) = harness.built
        assert built["active"] is None and built["run_registry"] is None
        assert built["adapter"] == "ELS2002Adapter"
        out = capsys.readouterr().out
        assert "run_registry:" not in out
        assert summary(out, "dataset") == "els_2002"
        assert not (harness.run_dir / "registry.yaml").exists()


class TestTheCheckFunctions:
    def test_resolve_run_dataset_with_a_run_registry(self) -> None:
        assert entry.resolve_run_dataset(None, None, run_registry_name="gen_demo") == "gen_demo"
        assert entry.resolve_run_dataset(None, {}, run_registry_name="gen_demo") == "gen_demo"
        assert entry.resolve_run_dataset("gen_demo", {"dataset": "gen_demo"}, run_registry_name="gen_demo") == "gen_demo"
        for cli, spec in (("els_2002", None), (None, {"dataset": "els_2002"}), ("gen_other", {"dataset": "gen_demo"})):
            with pytest.raises(rr.RunRegistryError) as caught:
                entry.resolve_run_dataset(cli, spec, run_registry_name="gen_demo")
            assert "No API call has been made." in str(caught.value)
        with pytest.raises(ValueError, match="given with no name"):
            entry.resolve_run_dataset(" ", None, run_registry_name="gen_demo")

    def test_resolve_run_dataset_without_one_is_unchanged(self) -> None:
        assert entry.resolve_run_dataset(None, None) == entry._DEFAULT_DATASET
        assert entry.resolve_run_dataset("els_2002", None) == "els_2002"
        with pytest.raises(ValueError) as caught:
            entry.resolve_run_dataset("gen_demo", {"dataset": "els_2002"})
        assert type(caught.value) is ValueError

    def test_check_resume_dataset_and_the_recorded_registry(self, tmp_path: Path) -> None:
        record = {"path": "registry.yaml", "sha256": "ab" * 32}
        (tmp_path / "checkpoint.json").write_text(json.dumps({"dataset_name": "gen_demo", "run_registry": record}), encoding="utf-8")
        with pytest.raises(ValueError) as caught:
            entry.check_resume_dataset(str(tmp_path), "gen_demo")
        assert "records a run registry" in str(caught.value)
        entry.check_resume_dataset(str(tmp_path), "gen_demo", run_registry_given=True)
        with pytest.raises(ValueError, match="for dataset 'gen_demo'"):
            entry.check_resume_dataset(str(tmp_path), "els_2002", run_registry_given=True)
        (tmp_path / "checkpoint.json").write_text(json.dumps({"dataset_name": "els_2002", "run_registry": None}), encoding="utf-8")
        entry.check_resume_dataset(str(tmp_path), "els_2002")
        for payload in ("{broken", json.dumps(["not", "a", "mapping"])):
            (tmp_path / "checkpoint.json").write_text(payload, encoding="utf-8")
            entry.check_resume_dataset(str(tmp_path), "els_2002")

    def test_the_spec_loader_with_a_run_registry_name(self, tmp_path: Path) -> None:
        folder = tmp_path / "run"
        folder.mkdir()
        data = yaml.safe_dump(REGISTRY, sort_keys=False).encode("utf-8")
        (folder / "registry.yaml").write_bytes(data)
        record = {"path": "registry.yaml", "sha256": hashlib.sha256(data).hexdigest()}
        spec = tmp_path / "spec.json"
        base = {"task_type": "prediction", "outcome_variable": "passed", "predictor_set": [{"variable": "score"}]}
        with rr.activated(folder, record):
            spec.write_text(json.dumps(dict(base, dataset="els_2002")), encoding="utf-8")
            with pytest.raises(rr.RunRegistryError) as caught:
                entry.load_locked_research_spec(str(spec), dataset="gen_demo", run_registry_name="gen_demo")
            assert "'els_2002'" in str(caught.value) and "'gen_demo'" in str(caught.value)
            spec.write_text(json.dumps(base), encoding="utf-8")
            loaded = entry.load_locked_research_spec(str(spec), dataset=None, run_registry_name="gen_demo")
            assert loaded["outcome_variable"] == "passed"
