"""Phase 1j batch 56c: start-time refusals for generated runs in src/main.py.

Every test runs with stand-ins only: BaseAgent.call_llm and Orchestrator.run
raise unconditionally so no model call or real run can ever start.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import dataset_texts as dt
from src import main as entry
from src import registry_resolver as rr
from src.agents.base import BaseAgent
from src.host_selftest import HOST_FALLBACK_VARIABLE, KEY_VARIABLES, PLACEHOLDER
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


BASE_REGISTRY: dict[str, Any] = {
    "name": "gen_demo_refuse",
    "display_name": "Demo Survey 2024",
    "data_file": "gen_demo_refuse/survey.sav",
    "levels": {"student": 2400},
    "temporal_order": ["wave_base", "wave_follow"],
    "survey_design": {
        "cluster": {"available": False, "reason": "none in file"},
        "replicate_weights": {"available": False, "reason": "none in file"},
    },
    "missingness": {"sentinel_codes_or_labels": [-9, "Missing"]},
    "variables": {
        "outcomes": [{"name": "outcome_y", "type": "binary", "wave": "wave_follow"}],
        "predictors": {
            "background": [
                {"name": "score_a", "type": "continuous", "wave": "wave_base"},
            ]
        },
    },
}


def _no_model_call(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("batch 56c tests never start a model call or orchestrator.run")


class _CliHarness:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.raw = tmp_path / "raw"
        self.raw.mkdir()
        self.run_dir = tmp_path / "out" / "run"
        self.config_data = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        self.config_data["paths"]["raw_data"] = str(self.raw)
        self.config_data["paths"]["output_base"] = str(tmp_path / "out")
        self.config_data["findings_memory"]["enabled"] = False
        self.config_path = tmp_path / "config.yaml"
        self._write_config()
        self.built: list[dict[str, Any]] = []
        self.spec_loads: list[dict[str, Any]] = []

    def _write_config(self) -> None:
        self.config_path.write_text(yaml.safe_dump(self.config_data), encoding="utf-8")

    def set_task_type(self, task_type: str) -> None:
        self.config_data["pipeline"]["task_type"] = task_type
        self._write_config()

    def write_registry(
        self, overrides: dict[str, Any] | None = None, *, remove_keys: tuple[str, ...] = ()
    ) -> Path:
        reg = copy.deepcopy(BASE_REGISTRY)
        if overrides:
            reg.update(overrides)
        for key in remove_keys:
            reg.pop(key, None)
        path = self.tmp / "given" / "registry_in.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(reg, sort_keys=False), encoding="utf-8")
        return path

    def write_spec(self, payload: Any, name: str = "spec.json") -> Path:
        path = self.tmp / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def invoke(self, *args: str, dry_run: bool = True) -> int:
        argv = ["edm-ars", "--config", str(self.config_path), "--output-dir", str(self.run_dir)]
        if dry_run:
            argv.append("--dry-run")
        argv.extend(args)
        self.monkeypatch.setattr(sys, "argv", argv)
        return entry.main()


@pytest.fixture()
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _CliHarness:
    for var in KEY_VARIABLES:
        monkeypatch.setenv(var, PLACEHOLDER)
    monkeypatch.setenv(HOST_FALLBACK_VARIABLE, "1")
    monkeypatch.setattr(BaseAgent, "call_llm", _no_model_call)
    monkeypatch.setattr(Orchestrator, "run", _no_model_call)

    h = _CliHarness(tmp_path, monkeypatch)
    real_orch = Orchestrator
    real_spec_loader = entry.load_locked_research_spec

    def _recording_orch(ctx: Any, config: dict, config_path: str = "config.yaml") -> Any:
        orch = real_orch(ctx, config, config_path=config_path)
        orch.findings_memory = None
        h.built.append({"dataset": ctx.dataset_name, "task_type": ctx.task_type})
        return orch

    def _recording_spec(*args: Any, **kwargs: Any) -> Any:
        h.spec_loads.append({"args": args, "kwargs": dict(kwargs)})
        return real_spec_loader(*args, **kwargs)

    monkeypatch.setattr(entry, "Orchestrator", _recording_orch)
    monkeypatch.setattr(entry, "load_locked_research_spec", _recording_spec)
    return h


def _assert_plain_refusal_artifacts(
    run_dir: Path, message: str, *, expect_study: str | None = None
) -> str:
    assert message.endswith("Start a new run folder. No API call has been made."), message
    assert (run_dir / "registry.yaml").is_file()
    assert not (run_dir / "run_status.json").exists()
    page = (run_dir / "run_outcome.md").read_text(encoding="utf-8")
    assert "This start was refused; nothing ran." in page
    assert "Start a new run folder." in page
    assert "No API call has been made." in page
    if expect_study:
        assert expect_study in page
    return page


class TestOneWavePredictionRefusal:
    @pytest.mark.parametrize("dry_run", [False, True])
    def test_one_wave_prediction_refused_without_spec(
        self, cli: _CliHarness, dry_run: bool
    ) -> None:
        cli.set_task_type("prediction")
        reg = cli.write_registry({"temporal_order": ["only_wave"]})
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), dry_run=dry_run)
        msg = str(caught.value)
        assert "prediction study" in msg
        assert "only one wave" in msg and "'only_wave'" in msg
        assert "at least two waves" in msg
        _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert cli.spec_loads == []
        assert cli.built == []

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_one_wave_prediction_with_locked_spec_uses_spec_task_type_before_spec_load(
        self, cli: _CliHarness, dry_run: bool
    ) -> None:
        cli.set_task_type("causal_soo")
        reg = cli.write_registry({"temporal_order": ["single_wave"]})
        spec = cli.write_spec(
            {
                "task_type": "prediction",
                "outcome_variable": "outcome_y",
                "predictor_set": [{"variable": "score_a", "wave": "single_wave"}],
            }
        )
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), "--research-spec", str(spec), dry_run=dry_run)
        msg = str(caught.value)
        assert "only one wave" in msg and "'single_wave'" in msg
        page = _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert "selection on observables" not in page
        assert cli.spec_loads == []
        assert cli.built == []

    @pytest.mark.parametrize(
        "temporal_value",
        [[], None, "single_wave_str", "__REMOVE__"],
    )
    def test_empty_missing_or_non_list_temporal_order_refused(
        self, cli: _CliHarness, temporal_value: Any
    ) -> None:
        cli.set_task_type("prediction")
        if temporal_value == "__REMOVE__":
            reg = cli.write_registry(remove_keys=("temporal_order",))
        else:
            reg = cli.write_registry({"temporal_order": temporal_value})
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), dry_run=True)
        msg = str(caught.value)
        assert "declare no waves" in msg
        assert "at least two waves" in msg
        _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert cli.built == []

    @pytest.mark.parametrize("task_type", ["psychometrics", "causal_soo"])
    def test_one_wave_non_prediction_task_passes_dry_run(
        self, cli: _CliHarness, task_type: str
    ) -> None:
        cli.set_task_type(task_type)
        reg = cli.write_registry({"temporal_order": ["only_wave"]})
        assert cli.invoke("--run-registry", str(reg), dry_run=True) == 0
        assert len(cli.built) == 1
        assert cli.built[0]["task_type"] == task_type

    def test_two_wave_prediction_passes_dry_run(self, cli: _CliHarness) -> None:
        cli.set_task_type("prediction")
        reg = cli.write_registry({"temporal_order": ["wave_base", "wave_follow"]})
        assert cli.invoke("--run-registry", str(reg), dry_run=True) == 0
        assert len(cli.built) == 1

    @pytest.mark.parametrize(
        "spec_payload",
        [
            "{not valid json",
            "[1, 2]",
            {"outcome_variable": "outcome_y"},
            {"task_type": ["prediction"]},
            "__MISSING_FILE__",
        ],
    )
    def test_malformed_or_untyped_spec_skips_precheck_and_gets_plain_outcome(
        self, cli: _CliHarness, spec_payload: Any
    ) -> None:
        cli.set_task_type("prediction")
        reg = cli.write_registry({"temporal_order": ["only_wave"]})
        if spec_payload == "__MISSING_FILE__":
            bad_spec = cli.tmp / "does_not_exist.json"
        else:
            bad_spec = cli.write_spec(spec_payload, name="broken.json")
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), "--research-spec", str(bad_spec), dry_run=True)
        msg = str(caught.value)
        assert "only one wave" not in msg
        _assert_plain_refusal_artifacts(cli.run_dir, msg)
        assert len(cli.spec_loads) == 1
        assert cli.built == []


class TestCausalDidRefusal:
    @pytest.mark.parametrize("via_spec", [False, True])
    @pytest.mark.parametrize("dry_run", [False, True])
    def test_causal_did_refused_at_start(
        self, cli: _CliHarness, via_spec: bool, dry_run: bool
    ) -> None:
        reg = cli.write_registry()
        extra: list[str] = []
        if via_spec:
            cli.set_task_type("prediction")
            spec = cli.write_spec({"task_type": "causal_did", "outcome_variable": "outcome_y"})
            extra = ["--research-spec", str(spec)]
        else:
            cli.set_task_type("causal_did")
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), *extra, dry_run=dry_run)
        msg = str(caught.value)
        assert "causal_did reads only the ELS:2002 and HSLS:09 panel in this version." in msg
        _assert_plain_refusal_artifacts(
            cli.run_dir, msg, expect_study="a difference-in-differences study"
        )
        assert cli.spec_loads == []
        assert cli.built == []


class TestLockedSpecOtherBlockingRefusals:
    @pytest.mark.parametrize("dry_run", [False, True])
    def test_structural_blocking_warning_gets_plain_outcome_not_one_wave(
        self, cli: _CliHarness, dry_run: bool
    ) -> None:
        cli.set_task_type("causal_soo")
        reg = cli.write_registry(
            {
                "temporal_order": ["wave_base", "wave_follow"],
                "variables": {
                    "outcomes": [{"name": "outcome_y", "type": "binary", "wave": "wave_follow"}],
                    "predictors": {
                        "background": [
                            {"name": "score_a", "type": "continuous", "wave": "wave_base"},
                            {"name": "score_late", "type": "continuous", "wave": "wave_follow"},
                        ]
                    },
                },
            }
        )
        spec = cli.write_spec(
            {
                "task_type": "prediction",
                "outcome_variable": "outcome_y",
                "predictor_set": [
                    {"variable": "score_a", "wave": "wave_base"},
                    {"variable": "score_late", "wave": "wave_follow"},
                ],
            }
        )
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), "--research-spec", str(spec), dry_run=dry_run)
        msg = str(caught.value)
        assert "failed structural validation" in msg and "score_late" in msg
        assert "only one wave" not in msg
        _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert len(cli.spec_loads) == 1
        assert cli.built == []

    def test_load_locked_research_spec_raises_valueerror_subclass(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad_causal.json"
        bad.write_text(
            json.dumps(
                {
                    "task_type": "causal_soo",
                    "outcome": {"variable": "out_y", "type": "binary"},
                    "primary_method": "M2",
                    "target_estimand_hint": "ATT",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(entry.LockedSpecValidationError) as caught:
            entry.load_locked_research_spec(str(bad))
        assert isinstance(caught.value, ValueError)

        bad_display = tmp_path / "bad_display.json"
        bad_display.write_text(
            json.dumps(
                {
                    "task_type": "causal_soo",
                    "treatment": {"variable": "treat_t", "operationalization": "binary"},
                    "outcome": {"variable": "out_y", "type": "binary"},
                    "adjustment_set": [{"variable": "cov_a"}],
                    "primary_method": "M2",
                    "target_estimand_hint": "ATT",
                    "required_displays": ["no_such_display_id"],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(entry.LockedSpecValidationError, match="no_such_display_id") as caught2:
            entry.load_locked_research_spec(str(bad_display))
        assert isinstance(caught2.value, ValueError)

    def test_generated_start_refusal_tail_is_idempotent(self) -> None:
        base = "Something failed."
        expected = "Something failed. Start a new run folder. No API call has been made."
        assert entry._generated_start_refusal_tail(base) == expected
        assert entry._generated_start_refusal_tail("Something failed. No API call has been made.") == expected
        assert entry._generated_start_refusal_tail("Something failed. Start a new run folder.") == expected
        assert entry._generated_start_refusal_tail(expected) == expected

    def test_mismatched_dataset_spec_preserves_54a_message_with_spec_study_kind(
        self, cli: _CliHarness
    ) -> None:
        cli.set_task_type("causal_soo")
        reg = cli.write_registry()
        spec = cli.write_spec(
            {
                "task_type": "prediction",
                "dataset": "els_2002",
                "outcome_variable": "outcome_y",
                "predictor_set": [{"variable": "score_a", "wave": "wave_base"}],
            }
        )
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), "--research-spec", str(spec), dry_run=True)
        msg = str(caught.value)
        assert "'els_2002'" in msg and "'gen_demo_refuse'" in msg
        assert msg.endswith("No API call has been made.")
        assert "Start a new run folder." not in msg
        page = (cli.run_dir / "run_outcome.md").read_text(encoding="utf-8")
        assert "This start was refused; nothing ran." in page
        assert "a prediction study" in page

    def test_resume_refusal_respects_existing_run_status_json(self, cli: _CliHarness) -> None:
        cli.set_task_type("psychometrics")
        reg = cli.write_registry({"temporal_order": ["only_wave"]})
        assert cli.invoke("--run-registry", str(reg), dry_run=True) == 0
        raw_reg = (cli.run_dir / "registry.yaml").read_bytes()
        import hashlib

        record = {"path": "registry.yaml", "sha256": hashlib.sha256(raw_reg).hexdigest()}
        (cli.run_dir / "checkpoint.json").write_text(
            json.dumps(
                {
                    "dataset_name": "gen_demo_refuse",
                    "output_dir": str(cli.run_dir),
                    "task_type": "prediction",
                    "current_state": "INITIALIZED",
                    "run_registry": record,
                }
            ),
            encoding="utf-8",
        )
        (cli.run_dir / "run_status.json").write_text("{}", encoding="utf-8")
        cli.set_task_type("prediction")
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), "--resume", dry_run=True)
        assert "only one wave" in str(caught.value)
        assert not (cli.run_dir / "run_outcome.md").exists()


class TestS6OrchestratorInitRefusal:
    @pytest.mark.parametrize("dry_run", [False, True])
    def test_table_mismatch_inside_real_orchestrator_init_gets_plain_outcome(
        self, cli: _CliHarness, monkeypatch: pytest.MonkeyPatch, dry_run: bool
    ) -> None:
        cli.set_task_type("prediction")
        reg = cli.write_registry()

        def _broken_substitute(source: str, text: str, dataset: Any = None, **_kwargs: Any) -> str:
            raise rr.RunRegistryError(
                f"Substitution table mismatch for {source!r}: expected 1 occurrence, found 0."
            )

        monkeypatch.setattr(dt, "substitute", _broken_substitute)
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), dry_run=dry_run)
        msg = str(caught.value)
        assert "Substitution table mismatch" in msg
        page = _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert "Substitution table mismatch" in page
        assert cli.built == []

    def test_dry_run_skill_table_mismatch_gets_plain_outcome_with_no_half_summary(
        self, cli: _CliHarness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli.set_task_type("prediction")
        reg = cli.write_registry()
        real_sub = dt.substitute

        def _broken_skill_sub(source: str, text: str, dataset: Any = None, **kwargs: Any) -> str:
            if source.startswith("skill:"):
                raise rr.RunRegistryError(
                    f"Substitution table mismatch for {source!r}: expected 1 occurrence, found 0."
                )
            return real_sub(source, text, dataset, **kwargs)

        monkeypatch.setattr(dt, "substitute", _broken_skill_sub)
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), dry_run=True)
        msg = str(caught.value)
        assert "Substitution table mismatch" in msg and "skill:" in msg
        out = capsys.readouterr().out
        assert "DRY RUN" not in out
        page = _assert_plain_refusal_artifacts(cli.run_dir, msg, expect_study="a prediction study")
        assert "Substitution table mismatch" in page


class TestMissingRawDataAndHandWrittenUnchanged:
    def test_generated_missing_raw_data_says_data_file_not_csv(self, cli: _CliHarness) -> None:
        cli.set_task_type("psychometrics")
        reg = cli.write_registry()
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--run-registry", str(reg), dry_run=False)
        msg = str(caught.value)
        assert "cannot run without its data file" in msg
        assert "without its CSV" not in msg
        _assert_plain_refusal_artifacts(cli.run_dir, msg)

    def test_hand_written_single_wave_and_did_unaffected(self, cli: _CliHarness) -> None:
        cli.set_task_type("prediction")
        assert cli.invoke("--dataset", "assistments_0910", dry_run=True) == 0
        assert cli.built[-1] == {"dataset": "assistments_0910", "task_type": "prediction"}

        cli.set_task_type("causal_did")
        assert cli.invoke("--dataset", "did_els_hsls_panel", dry_run=True) == 0
        assert cli.built[-1] == {"dataset": "did_els_hsls_panel", "task_type": "causal_did"}

        cli.set_task_type("prediction")
        with pytest.raises(SystemExit) as caught:
            cli.invoke("--dataset", "els_2002", dry_run=False)
        assert "cannot run without its CSV." in str(caught.value)
