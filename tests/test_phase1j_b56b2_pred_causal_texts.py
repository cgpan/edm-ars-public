"""Batch 56b-2: prediction and causal texts, new YAML source loaders, and feasibility floor.

Synthetic registries only, named ``gen_...``, with neutral lower-case variable
names, in temporary folders. No model call, no network, no writes outside
``tmp_path``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src import dataset_texts as dt
from src import registry_resolver as rr
from src.agents.base import BaseAgent, load_prompt
from src.agents.critic import Critic
from src.config import load_config
from src.dataset_adapter import GeneratedDatasetAdapter, create_dataset_adapter
from src.main import _is_advisory_warning
from src.skills import SkillRegistry
from src.task_template import _TASK_REGISTRY, create_task_template

ROOT = Path(__file__).resolve().parent.parent

HAND_WRITTEN_DATASETS: tuple[str, ...] = (
    "hsls09_public",
    "els_2002",
    "did_els_hsls_panel",
    "assistments_0910",
)

BASE: dict[str, Any] = {
    "name": "gen_demo",
    "display_name": "Demo Survey 2022",
    "data_file": "gen_demo/demo.sav",
    "levels": {"student": 4552},
    "temporal_order": ["wave_alpha", "wave_beta"],
    "survey_design": {
        "replicate_weights": {"available": False, "reason": "the file has none"},
    },
    "missingness": {"sentinel_codes_or_labels": [-9, "Missing"]},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary", "wave": "wave_beta"}],
        "predictors": {
            "background": [
                {"name": "score", "type": "continuous", "wave": "wave_alpha"},
                {
                    "name": "gender",
                    "type": "categorical",
                    "wave": "wave_alpha",
                    "protected_attribute": True,
                },
            ],
        },
    },
}

BANNED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"HSLS", re.I),
    re.compile(r"\bNCES\b", re.I),
    re.compile(r"\bBRR\b"),
    re.compile(r"raw CSV"),
    re.compile(r"base_year"),
    re.compile(r"public-use"),
    re.compile(r"\bD1\b"),
    re.compile(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b"),
)


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


def make_registry(**changes: Any) -> dict[str, Any]:
    content = copy.deepcopy(BASE)
    for key, value in changes.items():
        if value is None:
            content.pop(key, None)
        else:
            content[key] = value
    return content


def with_cluster(cluster: Any, **changes: Any) -> dict[str, Any]:
    content = make_registry(**changes)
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
        make_registry() if content is None else content,
        sort_keys=False,
    ).encode("utf-8")
    (folder / "registry.yaml").write_bytes(data)
    return folder, {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(data).hexdigest(),
        "source": "given.yaml",
    }


def _config() -> dict[str, Any]:
    cfg = load_config()
    cfg["paths"]["data_registry"] = str(ROOT / "data_registry")
    cfg["paths"]["agent_prompts"] = str(ROOT / "agent_prompts")
    return cfg


class _DummyAgent(BaseAgent):
    agent_name = "Dummy"

    def run(self, **kwargs: Any) -> Any:
        return None


class TestNewSlotsAndNoneOnlyVariants:
    @pytest.mark.parametrize(
        "levels,expected",
        [
            ({"student": 4552}, 4552),
            ({"student": 1}, 1),
            ({"student": 0}, None),
            ({"student": -10}, None),
            ({"student": True}, None),
            ({"student": False}, None),
            ({"student": "4552"}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_sample_n_extraction(self, levels: Any, expected: int | None) -> None:
        texts = dt.texts_for("gen_demo", make_registry(levels=levels))
        assert texts.sample_n == expected

    def test_hand_written_sample_n_is_none(self) -> None:
        for ds in (*HAND_WRITTEN_DATASETS, None):
            assert dt.texts_for(ds).sample_n is None

    def test_sample_n_missing_refused_when_slot_used(self, tmp_path: Path) -> None:
        content = make_registry(levels={})
        folder, record = run_folder(tmp_path, content)
        raw = (
            ROOT / "data_registry" / "evaluation_rubrics" / "methodological_checklist.yaml"
        ).read_text(encoding="utf-8")
        with rr.activated(folder, record):
            with pytest.raises(rr.RunRegistryError) as caught:
                dt.substitute("rubric:methodological_checklist.yaml", raw, "gen_demo")
        assert str(caught.value) == "The dataset texts for 'gen_demo' have no sample_n."

    def test_waves_slot_single_pass_no_cross_slot_expansion(self, tmp_path: Path) -> None:
        tricky_waves = [
            "wave: 1",
            "line1\nline2",
            'quote"and\\slash',
            "phase {dataset} {sample_n} {cluster_id} {waves}",
            "2022 [end]",
        ]
        content = with_cluster(
            {"available": True, "id_variable": "school_code"},
            temporal_order=tricky_waves,
        )
        folder, record = run_folder(tmp_path, content)
        raw = (ROOT / "data_registry" / "task_templates" / "prediction.yaml").read_text(
            encoding="utf-8"
        )
        with rr.activated(folder, record):
            out = dt.substitute("task-template:prediction.yaml", raw, "gen_demo")
        parsed = yaml.safe_load(out)
        got = parsed["required_specifications"]["predictor_set"]["item_schema"]["wave"]["values"]
        assert got == tricky_waves

    def test_none_only_variant_keeps_declared_and_checks_count_on_both(
        self, tmp_path: Path
    ) -> None:
        raw = yaml.safe_load(
            (ROOT / "agent_prompts" / "analyst_causal_itr.yaml").read_text(encoding="utf-8")
        )["system_prompt"]

        dec_folder, dec_record = run_folder(
            tmp_path,
            with_cluster({"available": True, "id_variable": "school_code"}),
            sub="dec",
        )
        none_folder, none_record = run_folder(tmp_path, make_registry(), sub="none")

        with rr.activated(dec_folder, dec_record):
            dec_out = dt.substitute("prompt:analyst_causal_itr.yaml", raw, "gen_demo")
            assert '      "se_method": "cluster_bootstrap",' in dec_out
            assert '      "se_method": "bootstrap",' not in dec_out
            # Count mismatch on the none-only entry MUST still raise on declared runs.
            broken = raw.replace('      "se_method": "cluster_bootstrap",', "", 1)
            with pytest.raises(rr.RunRegistryError, match="holds"):
                dt.substitute("prompt:analyst_causal_itr.yaml", broken, "gen_demo")

        with rr.activated(none_folder, none_record):
            none_out = dt.substitute("prompt:analyst_causal_itr.yaml", raw, "gen_demo")
            assert '      "se_method": "bootstrap",' in none_out
            assert '      "se_method": "cluster_bootstrap",' not in none_out

    def test_substitute_fixed_refuses_new_yaml_sources(self) -> None:
        for src_name in (
            "task-template:prediction.yaml",
            "rubric:methodological_checklist.yaml",
        ):
            with pytest.raises(rr.RunRegistryError, match="use substitute"):
                dt.substitute_fixed(src_name, "anything", "gen_demo")


class TestTaskTemplateAndChecklistLoaders:
    def test_hand_written_and_none_task_template_byte_identical(self) -> None:
        cfg = _config()
        expected_pred = yaml.safe_load(
            (ROOT / "data_registry" / "task_templates" / "prediction.yaml").read_text(
                encoding="utf-8"
            )
        )
        for ds in (*HAND_WRITTEN_DATASETS, None):
            agent = object.__new__(_DummyAgent)
            agent.config = cfg
            agent.task_template = create_task_template("prediction")
            agent.ctx = SimpleNamespace(dataset_name=ds)
            assert agent.load_task_template() == expected_pred

            agent_other = object.__new__(_DummyAgent)
            agent_other.config = cfg
            agent_other.task_template = create_task_template("psychometrics")
            agent_other.ctx = SimpleNamespace(dataset_name=ds)
            assert agent_other.load_task_template() == {}

    @pytest.mark.parametrize(
        "cluster_spec,display_name,waves",
        [
            pytest.param(
                {"available": True, "id_variable": "school_code"},
                "Survey: 2022 (A/B) - 'Part 1', v2.0",
                ["wave: 1", "phase {dataset}", "2022 [end]"],
                id="declared-tricky",
            ),
            pytest.param(None, None, [], id="none-unnamed-empty-waves"),
            pytest.param(
                {"available": True, "id_variable": "unit_grp"},
                "Demo Survey 2022",
                ["wave_alpha", "wave_beta"],
                id="declared-standard",
            ),
            pytest.param(
                None,
                "Demo Survey 2022",
                ["wave_alpha", "wave_beta"],
                id="none-standard",
            ),
        ],
    )
    def test_generated_load_task_template_parses_and_substitutes(
        self,
        tmp_path: Path,
        cluster_spec: dict[str, Any] | None,
        display_name: str | None,
        waves: list[str],
    ) -> None:
        cfg = _config()
        content = (
            with_cluster(cluster_spec, display_name=display_name, temporal_order=waves)
            if cluster_spec is not None
            else make_registry(display_name=display_name, temporal_order=waves)
        )
        folder, record = run_folder(tmp_path, content)
        agent = object.__new__(_DummyAgent)
        agent.config = cfg
        agent.task_template = create_task_template("prediction")
        agent.ctx = SimpleNamespace(dataset_name="gen_demo")

        with rr.activated(folder, record):
            loaded = agent.load_task_template()

        assert isinstance(loaded, dict)
        assert loaded["supported_datasets"] == [
            display_name if display_name is not None else "the dataset"
        ]
        req = loaded["required_specifications"]
        assert req["predictor_set"]["item_schema"]["wave"]["values"] == waves
        assert req["subgroup_analyses"]["recommended"] == []
        assert (display_name or "the dataset") in req["target_population"]["description"]

        dp = loaded["standard_workflow"]["data_preparation"]
        assert any("analytic_input.csv" in item for item in dp["inputs"])
        substeps = {s["id"]: s for s in dp["substeps"]}
        assert substeps["dp_01"]["name"] == "load_analytic_input"
        assert substeps["dp_03"]["name"] == "recode_missing_values"
        assert "Any nesting of the units" in substeps["dp_12"]["description"]

        checks = {c["id"]: c for c in dp["checks"]}
        assert "4,552" in checks["check_dp_analytic_n"]["description"]
        assert "1,000" in checks["check_dp_analytic_n"]["description"]
        assert "4,552" in checks["check_dp_retention"]["description"]
        assert "23,503" not in checks["check_dp_retention"]["description"]

        if cluster_spec is not None:
            cid = cluster_spec["id_variable"]
            assert cid in substeps["dp_09"]["description"]
            assert cid in substeps["dp_12"]["description"]
            assert cid in checks["check_dp_grouped_split"]["description"]
        else:
            assert substeps["dp_09"]["name"] == "train_test_split"
            assert "declares no cluster" in substeps["dp_09"]["description"]
            assert "declares no cluster" in substeps["dp_12"]["description"]
            assert "declares no cluster" in checks["check_dp_grouped_split"]["description"]

    def test_hand_written_and_none_checklist_byte_identical(self) -> None:
        cfg = _config()
        expected = yaml.safe_load(
            (
                ROOT / "data_registry" / "evaluation_rubrics" / "methodological_checklist.yaml"
            ).read_text(encoding="utf-8")
        )
        for ds in (*HAND_WRITTEN_DATASETS, None):
            for task in sorted(_TASK_REGISTRY.keys()):
                critic = object.__new__(Critic)
                critic.config = cfg
                critic.task_template = create_task_template(task)
                critic.ctx = SimpleNamespace(dataset_name=ds)
                assert critic._load_checklist() == expected

    @pytest.mark.parametrize(
        "cluster_spec,display_name,waves",
        [
            pytest.param(
                {"available": True, "id_variable": "school_code"},
                "Survey: 2022 (A/B) - 'Part 1', v2.0",
                ["wave: 1", "line1\nline2", 'quote"and\\slash', "phase {dataset} {waves}"],
                id="declared-tricky",
            ),
            pytest.param(None, None, [], id="none-empty-waves"),
        ],
    )
    def test_generated_load_checklist_parses_across_task_types(
        self,
        tmp_path: Path,
        cluster_spec: dict[str, Any] | None,
        display_name: str | None,
        waves: list[str],
    ) -> None:
        cfg = _config()
        content = (
            with_cluster(cluster_spec, display_name=display_name, temporal_order=waves)
            if cluster_spec is not None
            else make_registry(display_name=display_name, temporal_order=waves)
        )
        folder, record = run_folder(tmp_path, content)
        for task in ("prediction", "psychometrics", "causal_soo", "causal_itr"):
            critic = object.__new__(Critic)
            critic.config = cfg
            critic.task_template = create_task_template(task)
            critic.ctx = SimpleNamespace(dataset_name="gen_demo")
            with rr.activated(folder, record):
                loaded = critic._load_checklist()
            pf = {item["id"]: item for item in loaded["problem_formulation"]}
            dp = {item["id"]: item for item in loaded["data_preparation"]}
            sv = {item["id"]: item for item in loaded["substantive_validity"]}

            expected_label = ('"' + display_name + '"') if display_name else "the dataset"
            assert expected_label in pf["pf_01"]["check"]
            assert json.dumps(waves) in pf["pf_02"]["check"]
            assert "base_year" not in pf["pf_02"]["check"]
            assert expected_label in pf["pf_05"]["check"]
            assert "1,000" in pf["pf_06"]["description"]
            assert "4,552" in pf["pf_06"]["check"]
            assert "10,000-student floor does not apply" in pf["pf_06"]["check"]
            assert "Any nesting of the units" in dp["dp_07"]["check"]
            assert "earlier score predicts a later score" in sv["sv_02"]["check"]
            if cluster_spec is not None:
                assert cluster_spec["id_variable"] in dp["dp_07"]["check"]
            else:
                assert "declares no cluster" in dp["dp_07"]["check"]


class TestPredictionFeasibilityFloor:
    def test_generated_uses_1000_floor_not_10000(self) -> None:
        pred_tpl = create_task_template("prediction")
        reg = make_registry(levels={"student": 4552})
        reg["variables"]["outcomes"][0]["pct_missing"] = 10.0
        reg["variables"]["predictors"]["background"][0]["pct_missing"] = 0.0
        adapter = GeneratedDatasetAdapter(reg, "ab" * 32)
        spec_ok = {
            "outcome_variable": "passed",
            "predictor_set": [{"variable": "score", "wave": "wave_alpha"}],
            "novelty_score_self_assessment": 4,
        }
        # 4552 * 0.90 = 4096.8 -> above 1,000, below 10,000 -> NO warning
        assert pred_tpl.validate_research_spec(spec_ok, reg, adapter) == []

        # Exact boundary: 1,000 passes cleanly; 999 warns.
        reg_eq = make_registry(levels={"student": 1000})
        reg_eq["variables"]["outcomes"][0]["pct_missing"] = 0.0
        reg_eq["variables"]["predictors"]["background"][0]["pct_missing"] = 0.0
        assert pred_tpl.validate_research_spec(
            spec_ok, reg_eq, GeneratedDatasetAdapter(reg_eq, "ab" * 32)
        ) == []

        reg_999 = make_registry(levels={"student": 999})
        reg_999["variables"]["outcomes"][0]["pct_missing"] = 0.0
        reg_999["variables"]["predictors"]["background"][0]["pct_missing"] = 0.0
        w_999 = pred_tpl.validate_research_spec(
            spec_ok, reg_999, GeneratedDatasetAdapter(reg_999, "ab" * 32)
        )
        assert len(w_999) == 1
        assert w_999[0].startswith("Estimated analytic_n (999) may fall below 1,000")

        reg_low = copy.deepcopy(reg)
        reg_low["variables"]["outcomes"][0]["pct_missing"] = 85.0
        # 4552 * 0.15 = 682.8 -> below 1,000 -> advisory warning naming 4,552
        warnings_low = pred_tpl.validate_research_spec(spec_ok, reg_low, adapter)
        assert len(warnings_low) == 1
        msg = warnings_low[0]
        assert msg.startswith("Estimated analytic_n (683) may fall below 1,000")
        assert "4,552 students" in msg
        assert "10,000-student floor does not apply" in msg
        assert "HSLS" not in msg
        assert _is_advisory_warning(msg) is True

    def test_hand_written_keeps_10000_floor_and_exact_wording(self) -> None:
        pred_tpl = create_task_template("prediction")
        for ds in HAND_WRITTEN_DATASETS:
            adapter = create_dataset_adapter(ds)
            waves = adapter.get_temporal_order()
            w0 = waves[0]
            w1 = waves[-1]
            reg = {
                "name": ds,
                "levels": {"student": 4552},
                "temporal_order": list(waves),
                "variables": {
                    "outcomes": [{"name": "out_var", "wave": w1, "pct_missing": 10.0}],
                    "predictors": {
                        "grp": [{"name": "pred_a", "wave": w0, "pct_missing": 0.0}]
                    },
                },
            }
            spec = {
                "outcome_variable": "out_var",
                "predictor_set": [{"variable": "pred_a", "wave": w0}],
                "novelty_score_self_assessment": 4,
            }
            warnings_hw = pred_tpl.validate_research_spec(spec, reg, adapter)
            expected_feasibility = (
                "Estimated analytic_n (4097) may fall below 10,000 "
                "based on registry missingness. Consider swapping high-missingness "
                "predictors or relaxing the predictor set."
            )
            assert expected_feasibility in warnings_hw, (ds, warnings_hw)


class TestPromptsAndSkillsBehavior:
    def test_prompts_declared_and_none(self, tmp_path: Path) -> None:
        cfg = _config()
        dec_folder, dec_record = run_folder(
            tmp_path,
            with_cluster({"available": True, "id_variable": "school_code"}),
            sub="dec",
        )
        none_folder, none_record = run_folder(tmp_path, make_registry(), sub="none")

        with rr.activated(dec_folder, dec_record):
            de_dec = load_prompt("data_engineer", cfg, "prediction", dataset="gen_demo")[
                "system_prompt"
            ]
            an_dec = load_prompt("analyst", cfg, "prediction", dataset="gen_demo")[
                "system_prompt"
            ]
            pf_dec = load_prompt("problem_formulator", cfg, "prediction", dataset="gen_demo")[
                "system_prompt"
            ]
            soo_dec = load_prompt("analyst", cfg, "causal_soo", dataset="gen_demo")[
                "system_prompt"
            ]
            itr_dec = load_prompt("analyst", cfg, "causal_itr", dataset="gen_demo")[
                "system_prompt"
            ]

        with rr.activated(none_folder, none_record):
            de_none = load_prompt("data_engineer", cfg, "prediction", dataset="gen_demo")[
                "system_prompt"
            ]
            an_none = load_prompt("analyst", cfg, "prediction", dataset="gen_demo")[
                "system_prompt"
            ]
            soo_none = load_prompt("analyst", cfg, "causal_soo", dataset="gen_demo")[
                "system_prompt"
            ]
            itr_none = load_prompt("analyst", cfg, "causal_itr", dataset="gen_demo")[
                "system_prompt"
            ]

        assert "school_code" in de_dec
        assert '"school_reconstruction"' not in de_dec
        assert '"group_aware": true,' in de_dec
        assert "raw data file is **not mounted**" in de_dec
        assert "raw CSV" not in de_dec

        assert "No cluster ID files" in de_none
        assert '"school_reconstruction"' not in de_none
        assert '"split_method": "train_test_split",' in de_none
        assert '"group_aware": false,' in de_none

        assert "cluster IDs from `school_code`" in an_dec
        assert '"best_model_ci_clustered": [0.0, 0.0],' in an_dec
        assert "school\n  reconstruction metadata" not in an_dec
        assert "no cluster ID files" in an_none
        assert '  "icc": null,' in an_none
        assert '  "best_model_ci_clustered": null,' in an_none

        assert '"wave": "wave_id_from_registry_temporal_order"' in pf_dec
        assert "wave_id_from_dataset_skill" not in pf_dec

        assert "clustered on `school_code`" in soo_dec
        assert "heteroskedasticity-robust or bootstrap" in soo_none
        assert "bootstrap_matched_pairs" in soo_none

        assert "clustered on `school_code`" in itr_dec
        assert '"se_method": "cluster_bootstrap",' in itr_dec
        assert "bootstrap 95% CI" in itr_none
        assert '"se_method": "bootstrap",' in itr_none

    def test_skills_composed_through_registry_pin_phrases(self, tmp_path: Path) -> None:
        reg_skills = SkillRegistry(ROOT / "skills")
        dec_folder, dec_record = run_folder(
            tmp_path,
            with_cluster({"available": True, "id_variable": "school_code"}),
            sub="dec",
        )
        none_folder, none_record = run_folder(tmp_path, make_registry(), sub="none")

        checks = [
            (
                "prediction",
                "ProblemFormulator",
                "prediction-research-question-design",
                "Scan `predictor_set` against the registry descriptions",
                "this run's subset holds 4,552 students",
            ),
            (
                "prediction",
                "Analyst",
                "inner-cv-tuning-discipline",
                'pd.read_csv("train_school_ids.csv").iloc[:, 0].values  # cluster IDs from school_code',
                "without logging a missing-cluster-file fallback warning.",
            ),
            (
                "prediction",
                "Critic",
                "prediction-critic-checklist",
                "group-aware on `school_code` (group-disjoint)",
                "split_info.group_aware == false",
            ),
            (
                "prediction",
                "DataEngineer",
                "prediction-workflow-overview",
                "Read cluster IDs directly from the declared column `school_code`",
                "Plain 80/20 train/test split",
            ),
            (
                "prediction",
                "Writer",
                "prediction-methods-reporting",
                "clustered on `school_code`",
                "Row-level bootstrap 95% interval",
            ),
            (
                "prediction",
                "Writer",
                "paper-section-content-prediction",
                "When the split is group-aware on `school_code`",
                "Do not claim cross-context (cluster-disjoint) evaluation",
            ),
            (
                "prediction",
                "Analyst",
                "class-imbalance-parity",
                "under a group-aware split on\n`school_code`",
                "check\n`smote_meta[\"applied\"]` rather than assuming",
            ),
            (
                "causal_soo",
                "Analyst",
                "causal-propensity-score-matching",
                "grouped by `school_code`",
                '"se_method": "bootstrap_matched_pairs",',
            ),
            (
                "causal_soo",
                "Analyst",
                "causal-inverse-probability-weighting",
                'cluster_col: str = "_school_id",  # carries school_code via analysis_frame.csv',
                '"se_method": "robust_wls",',
            ),
            (
                "causal_soo",
                "Analyst",
                "causal-aipw-tmle",
                'clusters = df["_school_id"].values  # carries school_code via analysis_frame.csv',
                "row-level folds, since this dataset declares no cluster column",
            ),
            (
                "causal_soo",
                "Analyst",
                "causal-forest-cate",
                'group_col="_school_id",  # carries school_code via analysis_frame.csv',
                "group_col=None,",
            ),
            (
                "causal_soo",
                "Analyst",
                "causal-regression-adjustment",
                "cluster-robust on `school_code`",
                '"cluster_se_method": "hc3",',
            ),
            (
                "causal_soo",
                "Analyst",
                "subgroup-fairness-analysis",
                'cluster_col: str = "_school_id",  # carries school_code via analysis_frame.csv',
                "cluster_col: str | None = None,  # None: dataset declares no cluster column",
            ),
            (
                "causal_itr",
                "Analyst",
                "causal-itr-policy-learning",
                'groups=df["_school_id"])  # carries school_code via analysis_frame.csv',
                "groups=None)",
            ),
            (
                "causal_itr",
                "Analyst",
                "causal-itr-policy-value-evaluation",
                'groups=df["_school_id"])` (where\n`_school_id` in `analysis_frame.csv` carries `school_code`)',
                "`se_method: bootstrap` (row-level",
            ),
            (
                "causal_itr",
                "Critic",
                "critic-checklist-causal-itr",
                "Gain CI present via cluster bootstrap on `school_code`",
                '`se_method == "bootstrap"`',
            ),
        ]

        with rr.activated(dec_folder, dec_record):
            for task, stage, skill_name, expected_dec, _ in checks:
                composed = {
                    s.name: s.body
                    for s in reg_skills.match_and_compose(
                        stage=stage,
                        task_type=task,
                        dataset="gen_demo",
                        context="prediction reporting workflow subgroup",
                    )
                }
                assert skill_name in composed, (task, stage, skill_name)
                assert expected_dec in composed[skill_name], (skill_name, expected_dec)

        with rr.activated(none_folder, none_record):
            for task, stage, skill_name, _, expected_none in checks:
                composed = {
                    s.name: s.body
                    for s in reg_skills.match_and_compose(
                        stage=stage,
                        task_type=task,
                        dataset="gen_demo",
                        context="prediction reporting workflow subgroup",
                    )
                }
                assert skill_name in composed, (task, stage, skill_name)
                assert expected_none in composed[skill_name], (skill_name, expected_none)

    def test_scrubbed_sources_hold_no_banned_terms(self, tmp_path: Path) -> None:
        raw_sources = {
            "task-template:prediction.yaml": (
                ROOT / "data_registry" / "task_templates" / "prediction.yaml"
            ).read_text(encoding="utf-8"),
            "rubric:methodological_checklist.yaml": (
                ROOT / "data_registry" / "evaluation_rubrics" / "methodological_checklist.yaml"
            ).read_text(encoding="utf-8"),
            "prompt:data_engineer.yaml": yaml.safe_load(
                (ROOT / "agent_prompts" / "data_engineer.yaml").read_text(encoding="utf-8")
            )["system_prompt"],
            "prompt:problem_formulator.yaml": yaml.safe_load(
                (ROOT / "agent_prompts" / "problem_formulator.yaml").read_text(encoding="utf-8")
            )["system_prompt"],
            "skill:prediction-workflow-overview": SkillRegistry(ROOT / "skills")
            .get("prediction-workflow-overview")
            .body,
            "skill:prediction-methods-reporting": SkillRegistry(ROOT / "skills")
            .get("prediction-methods-reporting")
            .body,
            "skill:critic-checklist-causal-itr": SkillRegistry(ROOT / "skills")
            .get("critic-checklist-causal-itr")
            .body,
            "skill:class-imbalance-parity": SkillRegistry(ROOT / "skills")
            .get("class-imbalance-parity")
            .body,
            "skill:inner-cv-tuning-discipline": SkillRegistry(ROOT / "skills")
            .get("inner-cv-tuning-discipline")
            .body,
        }

        for mode, content in (
            ("declared", with_cluster({"available": True, "id_variable": "school_code"})),
            ("none", make_registry()),
        ):
            folder, record = run_folder(tmp_path, content, sub=f"clean_{mode}")
            with rr.activated(folder, record):
                for src_name, raw in raw_sources.items():
                    rendered = dt.substitute(src_name, raw, "gen_demo")
                    for pat in BANNED_PATTERNS:
                        hits = pat.findall(rendered)
                        assert not hits, (mode, src_name, pat.pattern, hits)
