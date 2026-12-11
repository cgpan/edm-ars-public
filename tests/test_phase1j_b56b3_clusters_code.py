"""Phase 1j batch 56b-3: declared clusters, no-cluster labels, and ICC provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src import analysis_engine as ae
from src import analysis_helpers as ah
from src import causal_data_contract as cdc
from src import data_extraction as de
from src import derived_metrics as dm
from src import numbers as num
from src import registry_resolver as rr
from src.agents.writer import Writer
from src.orchestrator import Orchestrator, _StageAbort
from src.skills.composer import resolve_references
from src.skills.schema import Skill


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


def _setup_gen_run_dir(
    tmp_path: Path,
    *,
    name: str = "gen_demo_clusters",
    cluster_available: bool = True,
    cluster_id: str | None = "school_code",
) -> tuple[Path, dict[str, str]]:
    run_dir = tmp_path / f"run_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if cluster_available:
        cluster_block: dict = {"available": True, "id_variable": cluster_id}
    else:
        cluster_block = {"available": False, "reason": "no school id in file"}
    reg = {
        "name": name,
        "display_name": "Demo Survey 2024",
        "data_file": f"{name}/survey.csv",
        "levels": {"student": 2500},
        "temporal_order": ["wave_base", "wave_follow"],
        "survey_design": {
            "cluster": cluster_block,
            "replicate_weights": {"available": False, "reason": "none in file"},
        },
        "missingness": {"sentinel_codes_or_labels": [-9, "Missing"]},
        "variables": {
            "outcomes": [{"name": "outcome_y", "type": "binary", "wave": "wave_follow"}],
            "predictors": {
                "background": [
                    {"name": "pred_a", "type": "continuous", "wave": "wave_base"},
                    {"name": "treat_flag", "type": "binary", "wave": "wave_base"},
                ]
            },
        },
    }
    raw = yaml.safe_dump(reg, sort_keys=False).encode("utf-8")
    (run_dir / "registry.yaml").write_bytes(raw)
    record = {"path": "registry.yaml", "sha256": hashlib.sha256(raw).hexdigest()}
    return run_dir, record


def _make_orch_stub(
    output_dir: Path,
    *,
    dataset_name: str,
    task_type: str = "causal_soo",
    run_registry: dict | None = None,
) -> tuple[Orchestrator, list[str], list[str]]:
    aborts: list[str] = []
    logs: list[str] = []
    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        output_dir=str(output_dir),
        dataset_name=dataset_name,
        run_registry=run_registry,
        research_spec={
            "task_type": task_type,
            "dataset": dataset_name,
            "treatment": {"variable": "treat_flag"},
            "outcome_variable": "outcome_y",
            "adjustment_set": [{"variable": "pred_a"}],
        },
        data_report={},
        causal_analysis_frame=None,
    )
    orch.dataset_adapter = SimpleNamespace(get_protected_attributes=lambda: [])
    orch._run_post_de_preflight = lambda: None
    orch._abort = lambda msg: aborts.append(str(msg))
    orch._log = lambda agent, msg: logs.append(f"{agent}: {msg}")

    def _host_defect(where: str, exc: BaseException) -> None:
        aborts.append(f"HOST_DEFECT({where}): {exc}")
        raise _StageAbort("host-defect")

    orch._host_check_could_not_run = _host_defect
    return orch, aborts, logs


def _write_clean_split(
    out_dir: Path,
    *,
    n_train: int = 12,
    n_test: int = 8,
    write_school_ids: bool = True,
    train_ids: list | None = None,
    test_ids: list | None = None,
    leak_cluster_col: str | None = None,
) -> None:
    rng = np.random.default_rng(11)
    tr_x = pd.DataFrame(
        {
            "treat_flag": ([0, 1] * ((n_train + 1) // 2))[:n_train],
            "pred_a": rng.normal(size=n_train),
        }
    )
    te_x = pd.DataFrame(
        {
            "treat_flag": ([0, 1] * ((n_test + 1) // 2))[:n_test],
            "pred_a": rng.normal(size=n_test),
        }
    )
    if leak_cluster_col:
        tr_x[leak_cluster_col] = list(range(1, n_train + 1))
    tr_x.to_csv(out_dir / "train_X.csv", index=False)
    te_x.to_csv(out_dir / "test_X.csv", index=False)
    pd.DataFrame({"outcome_y": ([0, 1] * ((n_train + 1) // 2))[:n_train]}).to_csv(
        out_dir / "train_y.csv", index=False
    )
    pd.DataFrame({"outcome_y": ([1, 0] * ((n_test + 1) // 2))[:n_test]}).to_csv(
        out_dir / "test_y.csv", index=False
    )
    if write_school_ids:
        t_ids = train_ids if train_ids is not None else [101 + (i // 3) for i in range(n_train)]
        e_ids = test_ids if test_ids is not None else [201 + (i // 2) for i in range(n_test)]
        pd.DataFrame({"cluster_id": t_ids}).to_csv(out_dir / "train_school_ids.csv", index=False)
        pd.DataFrame({"cluster_id": e_ids}).to_csv(out_dir / "test_school_ids.csv", index=False)


class TestExtractionDeclaredClusterStop:
    def test_generated_csv_stops_when_declared_cluster_column_missing(self, tmp_path: Path) -> None:
        raw_csv = tmp_path / "raw_survey.csv"
        pd.DataFrame({"outcome_y": [0, 1, 0, 1], "pred_a": [1.0, 2.0, 3.0, 4.0]}).to_csv(
            raw_csv, index=False
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        reg = {
            "name": "gen_demo_csv",
            "survey_design": {"cluster": {"available": True, "id_variable": "school_code"}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        adapter = SimpleNamespace(get_protected_attributes=lambda: [], get_name=lambda: "gen_demo_csv")
        with pytest.raises(de.DerivedVariableError, match="school_code") as exc_info:
            de.extract_analytic_input(
                dataset_name="gen_demo_csv",
                raw_path=str(raw_csv),
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=adapter,
            )
        assert "raw_survey.csv" in str(exc_info.value)

    def test_generated_csv_stops_with_case_spelling_hint(self, tmp_path: Path) -> None:
        raw_csv = tmp_path / "raw_case.csv"
        pd.DataFrame(
            {"outcome_y": [0, 1], "pred_a": [1.0, 2.0], "SCHOOL_CODE": [10, 20]}
        ).to_csv(raw_csv, index=False)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        reg = {
            "name": "gen_demo_case",
            "survey_design": {"cluster": {"available": True, "id_variable": "school_code"}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        adapter = SimpleNamespace(get_protected_attributes=lambda: [], get_name=lambda: "gen_demo_case")
        with pytest.raises(de.DerivedVariableError, match="SCHOOL_CODE") as exc_info:
            de.extract_analytic_input(
                dataset_name="gen_demo_case",
                raw_path=str(raw_csv),
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=adapter,
            )
        assert "spelled" in str(exc_info.value)

    def test_generated_csv_stops_when_available_true_and_id_variable_blank(
        self, tmp_path: Path
    ) -> None:
        raw_csv = tmp_path / "raw_blank.csv"
        pd.DataFrame({"outcome_y": [0, 1], "pred_a": [1.0, 2.0]}).to_csv(raw_csv, index=False)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        reg = {
            "name": "gen_demo_blank",
            "survey_design": {"cluster": {"available": True, "id_variable": "  "}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        adapter = SimpleNamespace(get_protected_attributes=lambda: [], get_name=lambda: "gen_demo_blank")
        with pytest.raises(de.DerivedVariableError, match="id_variable"):
            de.extract_analytic_input(
                dataset_name="gen_demo_blank",
                raw_path=str(raw_csv),
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=adapter,
            )

    def test_generated_csv_passes_when_cluster_present_or_none(self, tmp_path: Path) -> None:
        raw_csv = tmp_path / "raw_ok.csv"
        pd.DataFrame(
            {"outcome_y": [0, 1, 0, 1], "pred_a": [1.0, 2.0, 3.0, 4.0], "school_code": [11, 11, 22, 22]}
        ).to_csv(raw_csv, index=False)
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        adapter = SimpleNamespace(get_protected_attributes=lambda: [], get_name=lambda: "gen_demo_ok")

        out_dec = tmp_path / "out_dec"
        out_dec.mkdir()
        reg_dec = {
            "name": "gen_demo_ok",
            "survey_design": {"cluster": {"available": True, "id_variable": "school_code"}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        ext = de.extract_analytic_input(
            dataset_name="gen_demo_ok",
            raw_path=str(raw_csv),
            spec=spec,
            registry=reg_dec,
            output_dir=str(out_dec),
            adapter=adapter,
        )
        assert "school_code" in ext.columns

        out_none = tmp_path / "out_none"
        out_none.mkdir()
        reg_none = {
            "name": "gen_demo_ok",
            "survey_design": {"cluster": {"available": False, "id_variable": None}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        ext_none = de.extract_analytic_input(
            dataset_name="gen_demo_ok",
            raw_path=str(raw_csv),
            spec=spec,
            registry=reg_none,
            output_dir=str(out_none),
            adapter=adapter,
        )
        assert "school_code" not in ext_none.columns

    def test_hand_written_csv_unchanged_when_cluster_absent(self, tmp_path: Path) -> None:
        raw_csv = tmp_path / "raw_hw.csv"
        pd.DataFrame({"outcome_y": [0, 1], "pred_a": [1.0, 2.0]}).to_csv(raw_csv, index=False)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        reg = {
            "name": "hsls09_public",
            "survey_design": {"cluster": {"available": True, "id_variable": "ABSENT_COL"}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        ext = de.extract_analytic_input(
            dataset_name="hsls09_public",
            raw_path=str(raw_csv),
            spec=spec,
            registry=reg,
            output_dir=str(out_dir),
        )
        assert sorted(ext.columns) == ["outcome_y", "pred_a"]

    def test_generated_spss_stops_when_declared_cluster_column_missing(self, tmp_path: Path) -> None:
        pyreadstat = pytest.importorskip("pyreadstat")
        from src.spss_extraction import SpssExtractionStop

        raw_sav = tmp_path / "raw_survey.sav"
        pyreadstat.write_sav(
            pd.DataFrame({"outcome_y": [0.0, 1.0], "pred_a": [1.0, 2.0]}),
            str(raw_sav),
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        spec = {"task_type": "prediction", "outcome_variable": "outcome_y", "predictor_set": ["pred_a"]}
        reg = {
            "name": "gen_demo_sav",
            "survey_design": {"cluster": {"available": True, "id_variable": "school_code"}},
            "variables": {
                "outcomes": [{"name": "outcome_y", "type": "binary"}],
                "predictors": [{"name": "pred_a", "type": "continuous"}],
            },
        }
        adapter = SimpleNamespace(get_protected_attributes=lambda: [], get_name=lambda: "gen_demo_sav")
        with pytest.raises(SpssExtractionStop, match="school_code"):
            de.extract_analytic_input(
                dataset_name="gen_demo_sav",
                raw_path=str(raw_sav),
                spec=spec,
                registry=reg,
                output_dir=str(out_dir),
                adapter=adapter,
            )


class TestPostEngineeringClusterGate:
    def test_declared_cluster_gate_passes_clean_split_and_builds_causal_frame(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_ok", cluster_available=True)
        _write_clean_split(out_dir)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_ok", run_registry=rec)
            res = orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert res["validation_passed"] is True
            assert aborts == []
            frame = pd.read_csv(out_dir / "analysis_frame.csv")
            assert "_school_id" in frame.columns
            assert len(frame) == 20

    def test_declared_cluster_gate_accepts_string_school_ids(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_str", cluster_available=True)
        _write_clean_split(
            out_dir,
            n_train=6,
            n_test=4,
            train_ids=["SCH_A", "SCH_A", "SCH_B", "SCH_B", "SCH_C", "SCH_C"],
            test_ids=["SCH_D", "SCH_D", "SCH_E", "SCH_E"],
        )
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(
                out_dir, dataset_name="gen_gate_str", task_type="prediction", run_registry=rec
            )
            orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts == []

    def test_declared_cluster_gate_aborts_missing_test_cluster_file(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_miss", cluster_available=True)
        _write_clean_split(out_dir)
        (out_dir / "test_school_ids.csv").unlink()
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_miss", run_registry=rec)
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0] and "test_school_ids.csv" in aborts[0]
            assert not (out_dir / "analysis_frame.csv").exists()

    def test_declared_cluster_gate_aborts_row_mismatch(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_len", cluster_available=True)
        _write_clean_split(out_dir, n_train=6, n_test=4, test_ids=[201, 202, 203])
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_len", run_registry=rec)
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0] and "rows" in aborts[0]
            assert not (out_dir / "analysis_frame.csv").exists()

    @pytest.mark.parametrize(
        "bad_train_ids",
        [
            [101, None, 102, 102, 103, 103],
            [101, "   ", 102, 102, 103, 103],
            [101, -1, 102, 102, 103, 103],
            [101.0, -1.0, 102.0, 102.0, 103.0, 103.0],
            ["SCH_1", "-1", "SCH_2", "SCH_2", "SCH_3", "SCH_3"],
        ],
    )
    def test_declared_cluster_gate_aborts_nan_blank_or_minus_one(
        self, tmp_path: Path, bad_train_ids: list
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_bad", cluster_available=True)
        _write_clean_split(out_dir, n_train=6, n_test=4, train_ids=bad_train_ids)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_bad", run_registry=rec)
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0]
            assert not (out_dir / "analysis_frame.csv").exists()

    def test_declared_cluster_gate_aborts_cluster_column_leaked_in_x(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_leak", cluster_available=True)
        _write_clean_split(out_dir, n_train=6, n_test=4, leak_cluster_col="school_code")
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_leak", run_registry=rec)
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "school_code" in aborts[0] and "train_X.csv" in aborts[0]
            assert not (out_dir / "analysis_frame.csv").exists()

    def test_declared_cluster_gate_psychometrics_no_split_passes_and_bad_school_ids_aborts(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_psy", cluster_available=True)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(
                out_dir, dataset_name="gen_gate_psy", task_type="psychometrics", run_registry=rec
            )
            orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts == []

            pd.DataFrame({"school_code": [10, -1, 20]}).to_csv(
                out_dir / "school_ids.csv", index=False
            )
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "school_ids.csv" in aborts[0]

            # Stray train_school_ids.csv on a non-split task is also validated (C4).
            (out_dir / "school_ids.csv").unlink()
            aborts.clear()
            pd.DataFrame({"school_code": [10, -1, 20]}).to_csv(
                out_dir / "train_school_ids.csv", index=False
            )
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "train_school_ids.csv" in aborts[0]

    def test_declared_cluster_gate_run_registry_error_calls_host_defect(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_rre", cluster_available=True)
        # Registry is recorded on ctx but NOT activated -> texts_for_run raises RunRegistryError.
        orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_rre", run_registry=rec)
        with pytest.raises(_StageAbort):
            orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
        assert aborts and "HOST_DEFECT(the post-engineering cluster check)" in aborts[0]

    @pytest.mark.parametrize("bad_content", ["", "cluster_id\n"])
    def test_declared_cluster_gate_aborts_empty_or_zero_row_cluster_csv(
        self, tmp_path: Path, bad_content: str
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_gate_empty", cluster_available=True)
        _write_clean_split(out_dir, n_train=6, n_test=4)
        (out_dir / "test_school_ids.csv").write_text(bad_content, encoding="utf-8")
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(
                out_dir, dataset_name="gen_gate_empty", run_registry=rec
            )
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0] and "test_school_ids.csv" in aborts[0]

    def test_declared_cluster_gate_non_split_task_with_split_files_enforces_alignment(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_gate_psy_split", cluster_available=True
        )
        _write_clean_split(out_dir, n_train=6, n_test=4, write_school_ids=False)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(
                out_dir,
                dataset_name="gen_gate_psy_split",
                task_type="psychometrics",
                run_registry=rec,
            )
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0] and "train_school_ids.csv" in aborts[0]

    def test_none_cluster_gate_passes_without_cluster_files(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_gate_none", cluster_available=False, cluster_id=None
        )
        _write_clean_split(out_dir, write_school_ids=False)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(out_dir, dataset_name="gen_gate_none", run_registry=rec)
            orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts == []
            frame = pd.read_csv(out_dir / "analysis_frame.csv")
            assert "_school_id" not in frame.columns

    @pytest.mark.parametrize("filename", ["train_school_ids.csv", "test_school_ids.csv", "school_ids.csv"])
    def test_none_cluster_gate_aborts_on_any_cluster_file(
        self, tmp_path: Path, filename: str
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_gate_none_bad", cluster_available=False, cluster_id=None
        )
        _write_clean_split(out_dir, write_school_ids=False)
        pd.DataFrame({"cluster_id": [1, 2, 3]}).to_csv(out_dir / filename, index=False)
        with rr.activated(out_dir, rec):
            orch, aborts, _ = _make_orch_stub(
                out_dir, dataset_name="gen_gate_none_bad", run_registry=rec
            )
            with pytest.raises(_StageAbort):
                orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
            assert aborts and "cluster gate" in aborts[0] and filename in aborts[0]
            assert not (out_dir / "analysis_frame.csv").exists()

    def test_hand_written_run_bypasses_generated_cluster_gate(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "run_hw"
        out_dir.mkdir()
        _write_clean_split(out_dir, write_school_ids=False)
        orch, aborts, _ = _make_orch_stub(
            out_dir, dataset_name="hsls09_public", task_type="prediction"
        )
        orch._validate_de_outputs({"validation_passed": True, "analytic_n": 1500})
        assert aborts == []


class TestIccProvenanceAndWriterFlow:
    def test_declared_cluster_icc_end_to_end_orchestrator_numbers_writer(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_icc_dec", cluster_available=True, cluster_id="school_code"
        )
        y_vals = [0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0] * 3
        c_vals = [10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 40] * 3
        pd.DataFrame({"outcome_y": y_vals}).to_csv(out_dir / "test_y.csv", index=False)
        pd.DataFrame({"outcome_y": y_vals}).to_csv(out_dir / "train_y.csv", index=False)
        pd.DataFrame({"school_code": c_vals}).to_csv(out_dir / "test_school_ids.csv", index=False)
        pd.DataFrame({"school_code": c_vals}).to_csv(out_dir / "train_school_ids.csv", index=False)
        (out_dir / "results.json").write_text("{}", encoding="utf-8")
        (out_dir / "data_report.json").write_text("{}", encoding="utf-8")

        with rr.activated(out_dir, rec):
            orch, _, logs = _make_orch_stub(
                out_dir, dataset_name="gen_icc_dec", task_type="prediction", run_registry=rec
            )
            orch.ctx.data_report = {"school_reconstruction": {"note": "legacy"}}
            raw_res = {
                "icc": {
                    "cluster_source": "reconstructed pseudo-school clusters (public-use file)",
                    "validated": False,
                }
            }
            enriched = orch._enrich_derived_metrics(raw_res)
            icc = enriched["icc"]
            assert icc["status"] == "computed"
            assert icc["validated"] is True
            assert icc["cluster_source"] == "declared cluster column (school_code)"
            assert "validated_against_ground_truth" not in orch.ctx.data_report["school_reconstruction"]
            assert any("declared cluster column (school_code)" in m and "validated=true" in m for m in logs)
            assert not any("reconstructed clusters" in m for m in logs)

            entries = num.inventory(enriched, orch.ctx.data_report)
            icc_entries = [e for e in entries if e.key.startswith("results.icc")]
            assert icc_entries
            assert all(e.validated is True for e in icc_entries)
            assert all(e.caveat == "computed on declared cluster column (school_code)" for e in icc_entries)
            block = num.verified_numbers_block(icc_entries)
            assert "computed on declared cluster column (school_code)" in block
            assert "UNVALIDATED: reconstructed" not in block

            assert Writer._icc_keys(entries) == []

            def _must_not_call(*args, **kwargs):
                raise AssertionError("Writer must not rewrite a validated declared-cluster ICC sentence")

            writer_stub = SimpleNamespace(
                ctx=SimpleNamespace(unknown_key_rewrites=0, log=[], deleted_sentences=[]),
                agent_name="writer",
                max_tokens=0,
                _icc_keys=Writer._icc_keys,
                _extract_latex=Writer._extract_latex,
                _call_llm_recovering=_must_not_call,
            )
            sentence = "The school intraclass correlation was \\val{results.icc.icc}."
            kept = Writer._revise_until_valid(
                writer_stub, name="Results", body=sentence, allowed=[], entries=entries
            )
            assert kept == sentence
            assert writer_stub.ctx.deleted_sentences == []

    def test_none_cluster_icc_overwrites_fabricated_icc(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_icc_none", cluster_available=False, cluster_id=None
        )
        pd.DataFrame({"outcome_y": [0, 1, 0, 1]}).to_csv(out_dir / "test_y.csv", index=False)
        pd.DataFrame({"school_code": [1, 1, 2, 2]}).to_csv(
            out_dir / "test_school_ids.csv", index=False
        )
        (out_dir / "results.json").write_text("{}", encoding="utf-8")
        (out_dir / "data_report.json").write_text("{}", encoding="utf-8")
        with rr.activated(out_dir, rec):
            orch, _, logs = _make_orch_stub(
                out_dir, dataset_name="gen_icc_none", task_type="prediction", run_registry=rec
            )
            enriched = orch._enrich_derived_metrics(
                {"icc": {"status": "computed", "icc": 0.14, "n_clusters": 12}}
            )
            assert enriched["icc"] == {
                "status": "not_computable",
                "reason": "dataset declares no cluster column",
            }
            entries = num.inventory(enriched, orch.ctx.data_report)
            assert [e for e in entries if e.key.startswith("results.icc")] == []
            assert Writer._icc_keys(entries) == []
            assert not any("ICC computed" in m for m in logs)
            persisted = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            assert persisted["icc"]["status"] == "not_computable"

    def test_hand_written_icc_keeps_unvalidated_caveat_and_3arg_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out_dir = tmp_path / "run_hw"
        out_dir.mkdir()
        y_vals = [0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0] * 3
        c_vals = [10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 40] * 3
        pd.DataFrame({"outcome_y": y_vals}).to_csv(out_dir / "test_y.csv", index=False)
        pd.DataFrame({"pseudo_school_id": c_vals}).to_csv(
            out_dir / "test_school_ids.csv", index=False
        )
        orch, _, logs = _make_orch_stub(
            out_dir, dataset_name="hsls09_public", task_type="prediction"
        )
        enriched = orch._enrich_derived_metrics({})
        assert enriched["icc"]["validated"] is False
        assert enriched["icc"]["cluster_source"] == "reconstructed pseudo-school clusters (public-use file)"
        assert any("reconstructed clusters" in m and "validated=false" in m for m in logs)

        entries = num.inventory(enriched, orch.ctx.data_report)
        icc_keys = Writer._icc_keys(entries)
        assert "results.icc.icc" in icc_keys
        icc_entry = next(e for e in entries if e.key == "results.icc.icc")
        assert icc_entry.validated is False
        assert "UNVALIDATED: reconstructed pseudo-school clusters" in icc_entry.caveat

        # Verify 3-arg monkeypatch compatibility for hand-written runs.
        called_args: list[tuple] = []

        def _three_arg(out, res, rep):
            called_args.append((out, res, rep))
            return res, rep

        monkeypatch.setattr(dm, "enrich_artifacts", _three_arg)
        orch._enrich_derived_metrics({"meta": {}})
        assert len(called_args) == 1

    def test_writer_icc_keys_filters_strictly_on_validated_false(self) -> None:
        entries = [
            SimpleNamespace(key="results.icc.no_attr"),
            num.NumberEntry(
                key="results.icc.none_val",
                macro="results.icc.none_val",
                value=0.1,
                rendered=".10",
                source="results.icc.none_val",
                label="icc",
                validated=None,
            ),
            num.NumberEntry(
                key="results.icc.true_val",
                macro="results.icc.true_val",
                value=0.1,
                rendered=".10",
                source="results.icc.true_val",
                label="icc",
                validated=True,
            ),
            num.NumberEntry(
                key="results.icc.false_val",
                macro="results.icc.false_val",
                value=0.1,
                rendered=".10",
                source="results.icc.false_val",
                label="icc",
                validated=False,
            ),
            num.NumberEntry(
                key="results.other",
                macro="results.other",
                value=0.5,
                rendered=".50",
                source="results.other",
                label="other",
                validated=False,
            ),
        ]
        assert Writer._icc_keys(entries) == ["results.icc.false_val"]

    def test_enrich_derived_metrics_propagates_run_registry_error(self, tmp_path: Path) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_icc_rre", cluster_available=False)
        # Context records a run registry that is not activated -> must propagate, never swallow.
        orch, _, _ = _make_orch_stub(
            out_dir, dataset_name="gen_icc_rre", task_type="prediction", run_registry=rec
        )
        with pytest.raises(rr.RunRegistryError):
            orch._enrich_derived_metrics({"icc": {"icc": 0.12}})

    def test_generated_declared_without_cluster_csvs_does_not_log_reconstructed(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(
            tmp_path, name="gen_icc_nolog", cluster_available=True, cluster_id="school_code"
        )
        with rr.activated(out_dir, rec):
            orch, _, logs = _make_orch_stub(
                out_dir, dataset_name="gen_icc_nolog", task_type="psychometrics", run_registry=rec
            )
            orch._enrich_derived_metrics({"icc": {"icc": 0.08, "n_clusters": 15}})
            assert any("ICC present in results" in m for m in logs)
            assert not any("reconstructed clusters" in m for m in logs)

    def test_anova_icc_direct_defaults_and_declared_provenance(self) -> None:
        y = pd.Series([0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0] * 3, dtype=float)
        c = pd.Series([10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 40] * 3)
        default_icc = dm.anova_icc(y, c)
        assert default_icc["status"] == "computed"
        assert default_icc["validated"] is False
        assert default_icc["cluster_source"] == "reconstructed pseudo-school clusters (public-use file)"

        declared_icc = dm.anova_icc(
            y, c, validated=True, cluster_source="declared cluster column (school_code)"
        )
        assert declared_icc["status"] == "computed"
        assert declared_icc["validated"] is True
        assert declared_icc["cluster_source"] == "declared cluster column (school_code)"
        assert declared_icc["icc"] == pytest.approx(default_icc["icc"])

    def test_canonicalise_icc_preserves_numeric_icc_while_setting_declared_provenance(
        self, tmp_path: Path
    ) -> None:
        y = pd.Series([0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0] * 3, dtype=float)
        c = pd.Series([10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 40] * 3)
        pd.DataFrame({"outcome_y": y}).to_csv(tmp_path / "test_y.csv", index=False)
        pd.DataFrame({"school_code": c}).to_csv(tmp_path / "test_school_ids.csv", index=False)
        res_in = {
            "icc": {
                "icc": 0.2345,
                "n_clusters": 4,
                "avg_cluster_size": 9.0,
                "validated": False,
                "cluster_source": "reconstructed pseudo-school clusters (public-use file)",
            }
        }
        res_out, _ = dm.enrich_artifacts(
            str(tmp_path), res_in, {}, cluster_mode="declared", cluster_id="school_code"
        )
        assert res_out["icc"]["icc"] == pytest.approx(0.2345)
        assert res_out["icc"]["validated"] is True
        assert res_out["icc"]["cluster_source"] == "declared cluster column (school_code)"


class TestNoClusterSeLabels:
    def test_m2_matching_labels_clustered_vs_unclustered(self) -> None:
        rng = np.random.default_rng(19)
        n_rows = 120
        treat = np.array([1] * 40 + [0] * 80)
        covs = rng.normal(size=(n_rows, 2))
        outcome = 0.4 * treat + 0.2 * covs[:, 0] + rng.normal(scale=0.5, size=n_rows)
        groups = np.repeat(np.arange(1, 25), 5)
        ps = np.clip(0.35 + 0.1 * covs[:, 0], 0.05, 0.95)
        frame = pd.DataFrame(
            {"treat_t": treat, "out_y": outcome, "cov_a": covs[:, 0], "cov_b": covs[:, 1]}
        )

        plan_clustered = ae.CausalPlan(
            estimand="ATT",
            treatment="treat_t",
            outcome="out_y",
            covariates=("cov_a", "cov_b"),
            cluster="_school_id",
        )
        rec_clustered = ae.m2_matching(
            frame, plan_clustered, covs, ps, groups, ["cov_a", "cov_b"], "analytic"
        )
        assert rec_clustered["se_method"] == "cluster_bootstrap_matched_pairs"

        plan_none = ae.CausalPlan(
            estimand="ATT",
            treatment="treat_t",
            outcome="out_y",
            covariates=("cov_a", "cov_b"),
            cluster=None,
        )
        rec_none = ae.m2_matching(
            frame, plan_none, covs, ps, np.arange(n_rows), ["cov_a", "cov_b"], "analytic"
        )
        assert rec_none["se_method"] == "bootstrap_matched_pairs"

    def test_itr_crossfit_policy_value_labels_clustered_vs_unclustered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(23)
        n_rows = 120
        cov_a = rng.normal(size=n_rows)
        cov_b = rng.normal(size=n_rows)
        treat = rng.binomial(1, 0.5, size=n_rows)
        outcome = (0.3 + 0.4 * (cov_a > 0)) * treat + 0.2 * cov_b + rng.normal(scale=0.5, size=n_rows)
        groups = np.repeat(np.arange(1, 25), 5)
        frame = pd.DataFrame({"treat_t": treat, "out_y": outcome, "cov_a": cov_a, "cov_b": cov_b})

        dir_cl = tmp_path / "clustered"
        dir_cl.mkdir()
        monkeypatch.setattr(ah, "_itr_run_dir", lambda: str(dir_cl))
        with_groups = ah.itr_crossfit_policy_value(
            frame, "treat_t", "out_y", ["cov_a", "cov_b"], ["cov_a", "cov_b"],
            groups=groups, n_folds=3, n_boot=20, random_state=42,
        )
        assert with_groups["se_method"] == "cluster_bootstrap"
        rec_cl = json.loads((dir_cl / "itr_policy_value_record.json").read_text(encoding="utf-8"))["calls"][-1]
        assert rec_cl["clustered"] is True
        assert "cluster-bootstrap draws" in rec_cl["statistic"]

        dir_un = tmp_path / "unclustered"
        dir_un.mkdir()
        monkeypatch.setattr(ah, "_itr_run_dir", lambda: str(dir_un))
        without_groups = ah.itr_crossfit_policy_value(
            frame, "treat_t", "out_y", ["cov_a", "cov_b"], ["cov_a", "cov_b"],
            groups=None, n_folds=3, n_boot=20, random_state=42,
        )
        assert without_groups["se_method"] == "bootstrap"
        rec_un = json.loads((dir_un / "itr_policy_value_record.json").read_text(encoding="utf-8"))["calls"][-1]
        assert rec_un["clustered"] is False
        assert "cluster-bootstrap" not in rec_un["statistic"]
        assert "bootstrap draws" in rec_un["statistic"]


class TestReconstructSchoolIdsGenerated:
    def test_generated_dataset_neutral_note_and_no_944_expected(self) -> None:
        frame = pd.DataFrame(
            {
                "fp_a": np.repeat(np.linspace(0.0, 1.0, 25), 4),
                "fp_b": np.repeat(np.linspace(1.0, 2.0, 25), 4),
            }
        )
        ids, meta = ah.reconstruct_school_ids(
            frame, fingerprint_vars=["fp_a", "fp_b"], dataset_name="gen_demo_rec"
        )
        assert len(ids) == 100
        assert meta["n_clusters"] == 25
        assert meta["expected_n_schools"] is None
        assert meta["n_clusters_vs_expected_ratio"] is None
        assert meta["validation_passed"] is True
        assert meta["validated_against_ground_truth"] is False
        note = meta["validation_note"].lower()
        assert "suppressed" not in note
        assert "public-use" not in note
        assert "school" not in note
        assert "provisional" in note

    def test_generated_dataset_default_fingerprints_leak_no_hsls_names(self) -> None:
        frame = pd.DataFrame({"other_col": [1, 2, 3, 4]})
        ids, meta = ah.reconstruct_school_ids(frame, dataset_name="gen_demo_rec")
        assert (ids == -1).all()
        assert meta["expected_n_schools"] is None
        assert meta["fingerprint_vars_missing"] == []
        assert meta["validation_passed"] is False

    def test_explicit_none_expected_n_schools_does_not_crash(self) -> None:
        frame = pd.DataFrame({"fp_a": np.repeat(np.arange(25), 4)})
        _, meta = ah.reconstruct_school_ids(
            frame, fingerprint_vars=["fp_a"], expected_n_schools=None
        )
        assert meta["n_clusters"] == 25
        assert meta["expected_n_schools"] is None
        assert meta["n_clusters_vs_expected_ratio"] is None
        assert meta["validation_passed"] is True

        _, meta_neg = ah.reconstruct_school_ids(
            frame, fingerprint_vars=["fp_a"], expected_n_schools=-5
        )
        assert meta_neg["n_clusters_vs_expected_ratio"] is None

    def test_default_call_keeps_hsls_note_and_944(self) -> None:
        frame = pd.DataFrame({"fp_a": np.repeat(np.arange(25), 4)})
        _, meta = ah.reconstruct_school_ids(frame, fingerprint_vars=["fp_a"])
        assert meta["expected_n_schools"] == 944
        assert "suppressed" in meta["validation_note"].lower()
        assert "public-use file" in meta["validation_note"].lower()


class TestResolveReferencesNonStringDataset:
    def test_non_string_dataset_treated_as_none(self) -> None:
        base = Skill(
            name="base-skill",
            layer="methodology",
            description="base",
            body="body",
            references_skills=["restricted-skill"],
        )
        restricted = Skill(
            name="restricted-skill",
            layer="dataset",
            description="restricted",
            body="body",
            applicable_datasets=["hsls09_public"],
        )
        all_skills = {base.name: base, restricted.name: restricted}

        for bad_dataset in (None, 123, ["hsls09_public"], object()):
            resolved = resolve_references([base], all_skills, dataset=bad_dataset)  # type: ignore[arg-type]
            assert [s.name for s in resolved] == ["base-skill", "restricted-skill"]

        gen_resolved = resolve_references([base], all_skills, dataset="gen_demo")
        assert [s.name for s in gen_resolved] == ["base-skill"]


class TestCausalDataContractNoD1ForGenerated:
    def test_generated_run_error_messages_drop_d1_pointers(self, tmp_path: Path) -> None:
        spec_gen = {
            "task_type": "causal_soo",
            "dataset": "gen_demo_cdc",
            "treatment": {"variable": "treat_flag"},
            "adjustment_set": [{"variable": "cont_score"}],
        }
        reg_gen = {
            "name": "gen_demo_cdc",
            "variables": {"predictors": [{"name": "cont_score", "type": "continuous"}]},
        }

        pd.DataFrame({"treat_flag": [0, 1, 0, 1], "label_col": ["lo", "hi", "lo", "hi"]}).to_csv(
            tmp_path / "train_X.csv", index=False
        )
        with pytest.raises(cdc.CausalDataContractError) as exc2:
            cdc.assert_causal_soo_matrix_contract(tmp_path, spec_gen, reg_gen)
        assert "D1" not in str(exc2.value)
        assert "registry-type-aware encoding dispatch" in str(exc2.value)

        pd.DataFrame(
            {"treat_flag": [0, 1, 0, 1], "cont_score_a": [1, 0, 1, 0], "cont_score_b": [0, 1, 0, 1]}
        ).to_csv(tmp_path / "train_X.csv", index=False)
        with pytest.raises(cdc.CausalDataContractError) as exc3:
            cdc.assert_causal_soo_matrix_contract(tmp_path, spec_gen, reg_gen)
        assert "D1" not in str(exc3.value)
        assert "registry-type-aware encoding dispatch" in str(exc3.value)

        # Hand-written run preserves exact D1 wording on both Check 2 and Check 3.
        spec_hw = dict(spec_gen, dataset="hsls09_public")
        reg_hw = dict(reg_gen, name="hsls09_public")
        with pytest.raises(cdc.CausalDataContractError) as exc3_hw:
            cdc.assert_causal_soo_matrix_contract(tmp_path, spec_hw, reg_hw)
        assert "Fix the D1 dispatch for this variable." in str(exc3_hw.value)

        pd.DataFrame({"treat_flag": [0, 1, 0, 1], "label_col": ["lo", "hi", "lo", "hi"]}).to_csv(
            tmp_path / "train_X.csv", index=False
        )
        with pytest.raises(cdc.CausalDataContractError) as exc2_hw:
            cdc.assert_causal_soo_matrix_contract(tmp_path, spec_hw, reg_hw)
        assert "registry-type-aware encoding dispatch (D1)" in str(exc2_hw.value)

    def test_active_run_registry_fallback_when_spec_and_registry_omit_name(
        self, tmp_path: Path
    ) -> None:
        out_dir, rec = _setup_gen_run_dir(tmp_path, name="gen_cdc_active")
        pd.DataFrame({"treat_flag": [0, 1, 0, 1], "label_col": ["a", "b", "a", "b"]}).to_csv(
            out_dir / "train_X.csv", index=False
        )
        spec_unnamed = {
            "task_type": "causal_soo",
            "treatment": {"variable": "treat_flag"},
            "adjustment_set": [],
        }
        with rr.activated(out_dir, rec):
            with pytest.raises(cdc.CausalDataContractError) as exc:
                cdc.assert_causal_soo_matrix_contract(out_dir, spec_unnamed, None)
            assert "D1" not in str(exc.value)
            with pytest.raises(cdc.CausalDataContractError) as exc_empty:
                cdc.assert_causal_soo_matrix_contract(out_dir, spec_unnamed, {"name": ""})
            assert "D1" not in str(exc_empty.value)
