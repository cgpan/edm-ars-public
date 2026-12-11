"""Batch 56d: dataset names and neutral examples for generated runs.

Verifies:
- All five src/ code sites (ProblemFormulator, Writer, Analyst, OutlineAgent,
  design_selector) produce truthful, dataset-neutral text for generated runs
  (both with display_name and without display_name) while preserving hand-written
  runs byte-for-byte and keeping bare __new__ stand-ins without ctx safe.
- Writer dataset-name plain-prose guidance reaches every runnable task type and
  journal front matter, and _dataset_citation never leaks a gen_ identifier.
- Comprehensive S8 + S-c cleanliness sweep across every prompt (except causal_did
  prompts refused at start by 56c), every ungated skill, every task template,
  every rubric, template:conference, and every 56d code-built string (matching
  across underscore boundaries and catching ELS BY* codes, run IDs, and
  hand-written dataset slugs).

Zero network calls, zero LLM calls, zero writes outside tmp_path.
"""
from __future__ import annotations

import copy
import hashlib
import re
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import dataset_texts as dt
from src import registry_resolver as rr
from src.agents.analyst import Analyst, _REPAIR_HINTS
from src.agents.base import load_prompt
from src.agents.outline_agent import OutlineAgent
from src.agents.problem_formulator import ProblemFormulator
from src.agents.writer import Writer
from src.design_selector import did_feasible, rd_feasible
from src.orchestrator import _resolve_skill_caps
from src.registry_context import registry_for_prompt
from src.skills import SkillRegistry, load_skills_from_directory

_REAL_OUTLINE_RUN = OutlineAgent.run

ROOT = Path(__file__).resolve().parent.parent

HAND_WRITTEN_DATASETS: tuple[str, ...] = (
    "hsls09_public",
    "els_2002",
    "did_els_hsls_panel",
    "assistments_0910",
)

RUNNABLE_GENERATED_TASKS: tuple[str, ...] = (
    "prediction",
    "causal_soo",
    "causal_itr",
    "psychometrics",
)

BASE_REGISTRY: dict[str, Any] = {
    "name": "gen_demo",
    "data_file": "gen_demo/demo.sav",
    "levels": {"student": 4552},
    "temporal_order": ["wave_a", "wave_b"],
    "survey_design": {
        "replicate_weights": {"available": False, "reason": "none in file"},
    },
    "missingness": {"sentinel_codes_or_labels": [-9, "Missing"]},
    "variables": {
        "outcomes": [{"name": "passed", "type": "binary", "wave": "wave_b"}],
        "predictors": {
            "background": [
                {"name": "score", "type": "continuous", "wave": "wave_a"},
                {
                    "name": "gender",
                    "type": "categorical",
                    "wave": "wave_a",
                    "protected_attribute": True,
                },
            ]
        },
    },
}

# S8 + S-c banned patterns for generated-run texts, including underscore-prefixed
# codes (e.g. pdp_*), ELS base-year codes, historical run IDs, and hand-written slugs.
BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HSLS", re.compile(r"\bHSLS(?::09)?\b", re.I)),
    ("NCES", re.compile(r"\bNCES\b", re.I)),
    ("ELS", re.compile(r"\bELS(?::2002)?\b")),
    ("ASSISTments", re.compile(r"\bASSISTments\b", re.I)),
    ("hand-written dataset slug", re.compile(
        r"hsls09_public|els_2002|did_els_hsls_panel|assistments_0910", re.I
    )),
    ("944", re.compile(r"\b944\b")),
    ("23503", re.compile(r"23,?503")),
    ("pseudo-school", re.compile(r"pseudo[- ]?school", re.I)),
    ("college attendance", re.compile(r"college attendance", re.I)),
    ("college attendees", re.compile(r"college attendees", re.I)),
    ("9th/ninth-grade", re.compile(r"(?:9th|ninth)[- ]grade", re.I)),
    ("11th-grade", re.compile(r"(?:11th|eleventh)[- ]grade", re.I)),
    ("BRR", re.compile(r"\bBRR\b")),
    ("public-use", re.compile(r"\bpublic-use\b", re.I)),
    ("restricted-use", re.compile(r"\brestricted-use\b", re.I)),
    ("base_year", re.compile(r"\bbase_year\b")),
    ("raw CSV", re.compile(r"\braw CSV\b", re.I)),
    ("dataset run ID", re.compile(r"psy_(?:hsls|els)|ho_psy_|mtheff", re.I)),
    ("four-category / 4-point", re.compile(r"four-category|4-point", re.I)),
    ("upper HSLS code shape", re.compile(r"(?<![A-Za-z0-9])[A-Z][1-5][A-Z][A-Z0-9_]*\b")),
    ("lower x-wave code shape", re.compile(r"(?<![A-Za-z0-9])x[1-5][a-z][a-z0-9_]*\b")),
    ("ELS BY code shape", re.compile(r"(?<![A-Za-z0-9])BY[A-Z][A-Z0-9_]{2,}\b")),
)


@pytest.fixture(autouse=True)
def _no_leftover_registry():
    assert rr.active() is None
    yield
    if rr.active() is not None:
        rr._ACTIVE = None
        pytest.fail("test left a run registry active")


def _make_registry(
    *,
    display_name: str | None = None,
    cluster_id: str | None = None,
) -> dict[str, Any]:
    reg = copy.deepcopy(BASE_REGISTRY)
    if display_name is not None:
        reg["display_name"] = display_name
    if cluster_id is not None:
        reg["survey_design"]["cluster"] = {
            "available": True,
            "id_variable": cluster_id,
        }
    return reg


def _activate_folder(
    tmp_path: Path,
    reg: dict[str, Any],
    *,
    sub: str = "run",
) -> tuple[Path, dict[str, str]]:
    folder = tmp_path / sub
    folder.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_dump(reg, sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(raw)
    return folder, {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": "given.yaml",
    }


def _assert_clean(text: str, label: str) -> None:
    hits: list[tuple[str, list[str]]] = []
    for name, rx in BANNED_PATTERNS:
        found = rx.findall(text)
        if found:
            hits.append((name, found))
    assert not hits, f"{label} contains banned terms: {hits}"


class TestProblemFormulatorTexts:
    @pytest.mark.parametrize(
        "task_type,expected_phrase",
        [
            ("prediction", "a prediction research question"),
            ("causal_soo", "a causal (selection-on-observables) research question"),
            ("causal_itr", "a causal individualized-treatment-rule research question"),
            ("psychometrics", "a psychometric measurement research question"),
            ("other_kind", "a research question"),
        ],
    )
    @pytest.mark.parametrize(
        "display_name,expected_ds",
        [
            ("Survey 2022 (Grade 8)", '"Survey 2022 (Grade 8)"'),
            (None, "the dataset"),
        ],
    )
    def test_open_ended_task_uses_dataset_name_and_task_type(
        self,
        tmp_path: Path,
        task_type: str,
        expected_phrase: str,
        display_name: str | None,
        expected_ds: str,
    ) -> None:
        reg = _make_registry(display_name=display_name)
        folder, record = _activate_folder(tmp_path, reg)
        pf = ProblemFormulator.__new__(ProblemFormulator)
        pf.agent_name = "ProblemFormulator"
        pf.ctx = types.SimpleNamespace(
            dataset_name="gen_demo",
            task_type=task_type,
            output_dir=str(folder),
            run_registry=dict(record),
            locked_research_spec=None,
            research_spec=None,
            log=[],
        )
        with rr.activated(folder, record):
            msg = pf._build_user_message(
                registry=reg,
                task_template={},
                s2_context={},
                user_prompt=None,
                revision_instructions=None,
                locked_research_spec=None,
            )
        assert f"Design {expected_phrase} using {expected_ds}." in msg
        assert "gen_demo" not in msg.split("## Task", 1)[1]
        _assert_clean(msg.split("## Task", 1)[1], f"pf_task:{task_type}:{display_name}")
        assert "## Design Feasibility Report" in msg
        design_section = msg.split("## Design Feasibility Report", 1)[1].split("## ", 1)[0]
        _assert_clean(design_section, f"pf_design_report:{task_type}:{display_name}")

    def test_locked_spec_design_feasibility_report_is_clean_through_registry_for_prompt(
        self, tmp_path: Path
    ) -> None:
        reg = _make_registry(display_name="Survey 2022 (Grade 8)", cluster_id="school_code")
        folder, record = _activate_folder(tmp_path, reg)
        locked_spec = {
            "task_type": "causal_soo",
            "treatment": {"variable": "score"},
            "outcome_variable": "passed",
            "adjustment_set": ["gender"],
        }
        prompt_reg = registry_for_prompt(reg, locked_spec)
        pf = ProblemFormulator.__new__(ProblemFormulator)
        pf.agent_name = "ProblemFormulator"
        pf.ctx = types.SimpleNamespace(
            dataset_name="gen_demo",
            task_type="causal_soo",
            output_dir=str(folder),
            run_registry=dict(record),
            locked_research_spec=locked_spec,
            research_spec=None,
            log=[],
        )
        with rr.activated(folder, record):
            msg = pf._build_user_message(
                registry=prompt_reg,
                task_template={},
                s2_context={},
                user_prompt=None,
                revision_instructions=None,
                locked_research_spec=locked_spec,
            )
        assert "## Design Feasibility Report" in msg
        design_section = msg.split("## Design Feasibility Report", 1)[1].split("## ", 1)[0]
        _assert_clean(design_section, "pf_locked_design_report")
        _assert_clean(msg.split("## Task", 1)[1], "pf_locked_task")

    def test_open_ended_task_hand_written_unchanged(self) -> None:
        pf = ProblemFormulator.__new__(ProblemFormulator)
        pf.agent_name = "ProblemFormulator"
        pf.ctx = types.SimpleNamespace(
            dataset_name="hsls09_public",
            task_type="prediction",
            locked_research_spec=None,
            research_spec=None,
            log=[],
        )
        msg = pf._build_user_message(
            registry={},
            task_template={},
            s2_context={},
            user_prompt=None,
            revision_instructions=None,
            locked_research_spec=None,
        )
        assert "Design a prediction research question using the HSLS:09 dataset." in msg

    def test_search_query_instruction_clean_for_generated_and_unchanged_for_hand_written(
        self,
    ) -> None:
        captured: dict[str, str] = {}
        for ds in ("gen_demo", "hsls09_public"):
            pf = ProblemFormulator.__new__(ProblemFormulator)
            pf.agent_name = "ProblemFormulator"
            pf.ctx = types.SimpleNamespace(dataset_name=ds, task_type="prediction", log=[])

            def _fake_llm(prompt: str, max_tokens: int = 512, _ds: str = ds) -> str:
                captured[_ds] = prompt
                return '["student motivation", "survey measurement", "secondary education"]'

            pf.call_llm = _fake_llm  # type: ignore[method-assign]
            pf._generate_search_queries("student engagement and achievement")

        _assert_clean(captured["gen_demo"], "pf_search_queries:gen_demo")
        assert "raw variable codes" in captured["gen_demo"]
        assert "primary outcome or construct" in captured["gen_demo"]
        assert "'HSLS:09'" in captured["hsls09_public"]
        assert "'NCES'" in captured["hsls09_public"]


class TestWriterTextsAndDatasetQuoting:
    @staticmethod
    def _capture_front_task(
        dataset_name: str,
        *,
        output_dir: str = "/tmp/unused_writer_test",
        run_registry: dict[str, str] | None = None,
    ) -> str:
        captured: list[str] = []
        w = Writer.__new__(Writer)
        w.agent_name = "Writer"
        w.ctx = types.SimpleNamespace(
            dataset_name=dataset_name,
            task_type="prediction",
            output_dir=output_dir,
            run_registry=run_registry,
            log=[],
            errors=[],
        )
        w.config = {}
        w._numbers_entries = []

        class _Stop(Exception):
            pass

        def _stop_llm(prompt: str, **_kwargs: Any) -> str:
            captured.append(prompt)
            raise _Stop

        w._call_llm_recovering = _stop_llm  # type: ignore[method-assign]
        try:
            w._run_journal_sectionwise("BASE", "", profile=None, numbers_block="NUMS", entries=[])
        except _Stop:
            pass
        assert len(captured) == 1
        return captured[0]

    def test_front_task_named_and_unnamed_generated_and_hand_written(
        self, tmp_path: Path
    ) -> None:
        reg_named = _make_registry(display_name="Survey 2022 (Grade 8)")
        f_named, r_named = _activate_folder(tmp_path, reg_named, sub="named")
        with rr.activated(f_named, r_named):
            front_named = self._capture_front_task(
                "gen_demo", output_dir=str(f_named), run_registry=dict(r_named)
            )
        _assert_clean(front_named, "writer_front_task:named")
        assert 'write "Survey 2022 (Grade 8)" plain (without quotation marks) and verbatim' in front_named
        assert "gen_demo" not in front_named

        reg_unnamed = _make_registry(display_name=None)
        f_unnamed, r_unnamed = _activate_folder(tmp_path, reg_unnamed, sub="unnamed")
        with rr.activated(f_unnamed, r_unnamed):
            front_unnamed = self._capture_front_task(
                "gen_demo", output_dir=str(f_unnamed), run_registry=dict(r_unnamed)
            )
        _assert_clean(front_unnamed, "writer_front_task:unnamed")
        assert "without quotation marks" not in front_unnamed
        assert "longer full title), a" in front_unnamed
        assert "gen_demo" not in front_unnamed

        front_hw = self._capture_front_task("hsls09_public")
        assert "and keep 'HSLS:09' exactly as written" in front_hw

    def test_dataset_citation_never_leaks_gen_identifier(self, tmp_path: Path) -> None:
        reg_named = _make_registry(display_name="Survey 2022 (Grade 8)")
        f_named, r_named = _activate_folder(tmp_path, reg_named, sub="cit_named")
        w_named = Writer.__new__(Writer)
        w_named.ctx = types.SimpleNamespace(
            dataset_name="gen_demo", output_dir=str(f_named), run_registry=dict(r_named)
        )
        with rr.activated(f_named, r_named):
            assert w_named._dataset_citation() == "Survey 2022 (Grade 8)"

        reg_unnamed = _make_registry(display_name=None)
        f_unnamed, r_unnamed = _activate_folder(tmp_path, reg_unnamed, sub="cit_unnamed")
        w_unnamed = Writer.__new__(Writer)
        w_unnamed.ctx = types.SimpleNamespace(
            dataset_name="gen_demo", output_dir=str(f_unnamed), run_registry=dict(r_unnamed)
        )
        with rr.activated(f_unnamed, r_unnamed):
            assert w_unnamed._dataset_citation() == "the dataset"

        w_hw = Writer.__new__(Writer)
        w_hw.ctx = types.SimpleNamespace(dataset_name="hsls09_public")
        assert "HSLS:09" in w_hw._dataset_citation()

    @pytest.mark.parametrize("task_type", RUNNABLE_GENERATED_TASKS)
    @pytest.mark.parametrize(
        "display_name,expected_phrase",
        [
            ("Survey 2022 (Grade 8)", 'Refer to "Survey 2022 (Grade 8)" in plain prose'),
            (None, "Refer to the dataset in plain prose"),
        ],
    )
    def test_writer_receives_plain_dataset_name_rule_for_every_task_type(
        self,
        tmp_path: Path,
        task_type: str,
        display_name: str | None,
        expected_phrase: str,
    ) -> None:
        reg = _make_registry(display_name=display_name, cluster_id="school_code")
        folder, record = _activate_folder(tmp_path, reg)
        sr = SkillRegistry(ROOT / "skills")
        with rr.activated(folder, record):
            composed = sr.match_and_compose(
                stage="Writer",
                task_type=task_type,
                dataset="gen_demo",
                context="",
                top_k_per_layer=_resolve_skill_caps(task_type),
            )
        bodies = "\n".join(s.body for s in composed)
        assert expected_phrase in bodies
        assert "never wrap a" in bodies and "quotation marks" in bodies


class TestAnalystTexts:
    def test_display_contract_generated_vs_hand_written(self) -> None:
        for fam, helper in (("causal_itr", "policy_values_plot"), ("psychometrics", "dif_dotplot")):
            spec = {
                "task_type": fam,
                "required_displays": [
                    {"id": "d1", "kind": "figure", "helper": helper, "estimand": "e", "title": "t"}
                ],
            }
            an_gen = Analyst.__new__(Analyst)
            an_gen.ctx = types.SimpleNamespace(dataset_name="gen_demo", task_type=fam)
            gen_block = an_gen._display_contract_block(spec)
            _assert_clean(gen_block, f"analyst_display_contract:{fam}")
            if fam == "causal_itr":
                assert "estimated outcome under the rule." in gen_block
            else:
                assert "NEVER pass facet_ns by hand" in gen_block
                assert "NEVER overwrite" in gen_block

            an_hw = Analyst.__new__(Analyst)
            an_hw.ctx = types.SimpleNamespace(dataset_name="hsls09_public", task_type=fam)
            hw_block = an_hw._display_contract_block(spec)
            if fam == "causal_itr":
                assert "college attendance" in hw_block
            else:
                assert "psy_hsls" in hw_block

    def test_bare_new_analyst_without_ctx_does_not_crash(self) -> None:
        spec = {
            "task_type": "causal_itr",
            "required_displays": [
                {"id": "d1", "kind": "figure", "helper": "policy_values_plot", "estimand": "e", "title": "t"}
            ],
        }
        bare = Analyst.__new__(Analyst)
        bare.MAX_RETRIES = 3
        block = bare._display_contract_block(spec)
        assert "DATA CONTRACT" in block
        msg = bare._build_fix_message(
            code="y = df['target']",
            exec_result={"stderr": "KeyError: 'target'", "stdout": ""},
            attempt=1,
        )
        assert _REPAIR_HINTS["KeyError"] in msg

    def test_display_contract_drift_raises_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        altered = dict(Analyst._DISPLAY_DATA_CONTRACT)
        altered["causal_itr"] = ["policy_values_plot: drifted text without expected snippet."]
        monkeypatch.setattr(Analyst, "_DISPLAY_DATA_CONTRACT", altered)
        spec = {
            "task_type": "causal_itr",
            "required_displays": [
                {"id": "d1", "kind": "figure", "helper": "policy_values_plot", "estimand": "e", "title": "t"}
            ],
        }
        an_gen = Analyst.__new__(Analyst)
        an_gen.ctx = types.SimpleNamespace(dataset_name="gen_demo", task_type="causal_itr")
        with pytest.raises(rr.RunRegistryError, match="display contract changed"):
            an_gen._display_contract_block(spec)

    def test_keyerror_and_non_keyerror_fix_messages_generated_vs_hand_written(self) -> None:
        an_gen = Analyst.__new__(Analyst)
        an_gen.MAX_RETRIES = 3
        an_gen.ctx = types.SimpleNamespace(dataset_name="gen_demo", task_type="prediction")
        gen_msg = an_gen._build_fix_message(
            code="y = df['target']",
            exec_result={"stderr": "KeyError: 'target'", "stdout": ""},
            attempt=1,
        )
        _assert_clean(gen_msg, "analyst_keyerror_fix:gen_demo")
        assert "ACTUAL outcome variable from research_spec" in gen_msg

        gen_val_msg = an_gen._build_fix_message(
            code="int('bad')",
            exec_result={"stderr": "ValueError: invalid literal", "stdout": ""},
            attempt=1,
        )
        assert _REPAIR_HINTS["ValueError"] in gen_val_msg

        an_hw = Analyst.__new__(Analyst)
        an_hw.MAX_RETRIES = 3
        an_hw.ctx = types.SimpleNamespace(dataset_name="hsls09_public", task_type="prediction")
        hw_msg = an_hw._build_fix_message(
            code="y = df['target']",
            exec_result={"stderr": "KeyError: 'target'", "stdout": ""},
            attempt=1,
        )
        assert _REPAIR_HINTS["KeyError"] in hw_msg


class TestOutlineAgentAndDesignSelector:
    def test_outline_surprising_features_empty_for_generated_run(
        self, tmp_path: Path
    ) -> None:
        sample_results = {
            "primary_metric": "AUC",
            "all_models": {"rf": {"auc": 0.80}, "gb": {"auc": 0.81}},
            "top_features": [
                {"feature": "math_score"},
                {"feature": "family_wealth"},
                {"feature": "school_belonging"},
            ],
        }
        gen_triggers = OutlineAgent._detect_emphasis_triggers(
            sample_results, {}, dataset_name="gen_demo"
        )
        assert gen_triggers["surprising_features"] == []

        hw_triggers = OutlineAgent._detect_emphasis_triggers(
            sample_results, {}, dataset_name="hsls09_public"
        )
        assert hw_triggers["surprising_features"] == [
            "math_score",
            "family_wealth",
            "school_belonging",
        ]
        assert OutlineAgent._detect_emphasis_triggers(sample_results, {}) == hw_triggers

        # Behavioral check through OutlineAgent.run
        oa = OutlineAgent.__new__(OutlineAgent)
        oa.agent_name = "OutlineAgent"
        oa.max_tokens = 2000
        oa.ctx = types.SimpleNamespace(
            dataset_name="gen_demo",
            output_dir=str(tmp_path),
            research_spec={"research_question": "q"},
            data_report={},
            results_object=sample_results,
        )
        seen: list[str] = []

        def _fake_llm(msg: str, max_tokens: int = 2000) -> str:
            seen.append(msg)
            return '{"sections": []}'

        oa.call_llm = _fake_llm  # type: ignore[method-assign]
        _REAL_OUTLINE_RUN(oa)
        assert len(seen) == 1
        assert '"surprising_features":[]' in seen[0]

    def test_design_selector_rd_and_did_clean_for_generated_runs(self) -> None:
        reg_gen = {"name": "gen_demo"}
        reg_gen_partner = {
            "name": "gen_demo",
            "design_feasibility": {"multi_cohort_partner": "other_survey"},
        }
        rd_gen = rd_feasible(reg_gen)
        did_gen = did_feasible(reg_gen)
        did_gen_partner = did_feasible(reg_gen_partner)
        assert not rd_gen.feasible
        assert not did_gen.feasible
        assert did_gen_partner.executable_task_type is None
        _assert_clean(" ".join(rd_gen.reasons), "rd_feasible:gen_demo")
        _assert_clean(" ".join(did_gen.reasons), "did_feasible:gen_demo")
        _assert_clean(" ".join(did_gen_partner.reasons), "did_feasible_partner:gen_demo")
        assert "did_els_hsls_panel" not in " ".join(did_gen_partner.reasons)

        # Hand-written keeps exact existing strings.
        rd_hw = rd_feasible({"name": "hsls09_public"})
        did_hw = did_feasible({"name": "hsls09_public"})
        did_hw_partner = did_feasible(
            {"name": "hsls09_public", "design_feasibility": {"multi_cohort_partner": "els_2002"}}
        )
        assert "public-use files" in " ".join(rd_hw.reasons)
        assert "ELS:2002 onboarding" in " ".join(did_hw.reasons)
        assert "did_els_hsls_panel" in " ".join(did_hw_partner.reasons)
        # Non-dict / None registry stays safe.
        assert not rd_feasible(None).feasible  # type: ignore[arg-type]
        assert not did_feasible(None).feasible  # type: ignore[arg-type]

    def test_unactivated_generated_run_raises_loudly_at_registry_sites(self) -> None:
        pf = ProblemFormulator.__new__(ProblemFormulator)
        pf.agent_name = "ProblemFormulator"
        pf.ctx = types.SimpleNamespace(
            dataset_name="gen_demo",
            task_type="prediction",
            locked_research_spec=None,
            research_spec=None,
            log=[],
        )
        with pytest.raises(rr.RunRegistryError):
            pf._build_user_message(
                registry={},
                task_template={},
                s2_context={},
                user_prompt=None,
                revision_instructions=None,
                locked_research_spec=None,
            )

        w = Writer.__new__(Writer)
        w.agent_name = "Writer"
        w.ctx = types.SimpleNamespace(dataset_name="gen_demo", log=[], errors=[])
        w.config = {}
        w._numbers_entries = []
        with pytest.raises(rr.RunRegistryError):
            w._dataset_citation()
        with pytest.raises(rr.RunRegistryError):
            w._run_journal_sectionwise("BASE", "", profile=None, numbers_block="NUMS", entries=[])


class TestComprehensiveGeneratedTextCleanliness:
    """S8 + S-c end-to-end cleanliness sweep across all generated-run texts."""

    @pytest.mark.parametrize(
        "cluster_id",
        [pytest.param("school_code", id="declared"), pytest.param(None, id="none")],
    )
    @pytest.mark.parametrize(
        "display_name",
        [pytest.param("Survey 2022 (Grade 8)", id="named"), pytest.param(None, id="unnamed")],
    )
    def test_all_runnable_prompts_skills_templates_and_rubrics_are_clean(
        self,
        tmp_path: Path,
        cluster_id: str | None,
        display_name: str | None,
    ) -> None:
        reg = _make_registry(display_name=display_name, cluster_id=cluster_id)
        folder, record = _activate_folder(tmp_path, reg)

        sources: dict[str, str] = {}
        for path in sorted((ROOT / "agent_prompts").glob("*.yaml")):
            if ".v1." in path.name or "causal_did" in path.name:
                continue
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            sources["prompt:" + path.name] = data["system_prompt"]

        for skill in load_skills_from_directory(ROOT / "skills"):
            if not skill.applicable_datasets:
                sources["skill:" + skill.name] = skill.body

        sources["template:conference"] = (
            ROOT / "templates" / "paper_template_v2.tex"
        ).read_text(encoding="utf-8")

        for path in sorted((ROOT / "data_registry" / "task_templates").glob("*.yaml")):
            sources["task-template:" + path.name] = path.read_text(encoding="utf-8")

        for path in sorted((ROOT / "data_registry" / "evaluation_rubrics").glob("*.yaml")):
            sources["rubric:" + path.name] = path.read_text(encoding="utf-8")

        d1_word = re.compile(r"\bD1\b")
        with rr.activated(folder, record):
            for source, text in sources.items():
                sub = dt.substitute(source, text, "gen_demo", output_dir=folder)
                _assert_clean(sub, f"{source} ({cluster_id}, {display_name})")
                if source != "prompt:verifier.yaml":
                    assert not d1_word.search(sub), f"{source} still contains D1"
                assert "{dataset}" not in sub, source
                assert "{cluster_id}" not in sub, source
                assert "{sample_n}" not in sub, source
                assert "{waves}" not in sub, source

    def test_prediction_rigor_extensions_cluster_aware_and_missingness_clean(
        self, tmp_path: Path
    ) -> None:
        by_name = {s.name: s.body for s in load_skills_from_directory(ROOT / "skills")}

        reg_decl = _make_registry(display_name="Survey 2022", cluster_id="school_code")
        f_decl, r_decl = _activate_folder(tmp_path, reg_decl, sub="rigor_decl")
        with rr.activated(f_decl, r_decl):
            rigor_decl = dt.substitute(
                "skill:prediction-rigor-extensions",
                by_name["prediction-rigor-extensions"],
                "gen_demo",
                output_dir=f_decl,
            )
            miss_decl = dt.substitute(
                "skill:missingness-tiered-protocol",
                by_name["missingness-tiered-protocol"],
                "gen_demo",
                output_dir=f_decl,
            )
        assert "school_ids=test_school_ids,  # from school_code" in rigor_decl
        assert "see the dataset-layer" not in miss_decl

        reg_none = _make_registry(display_name="Survey 2022", cluster_id=None)
        f_none, r_none = _activate_folder(tmp_path, reg_none, sub="rigor_none")
        with rr.activated(f_none, r_none):
            rigor_none = dt.substitute(
                "skill:prediction-rigor-extensions",
                by_name["prediction-rigor-extensions"],
                "gen_demo",
                output_dir=f_none,
            )
        assert "school_ids=None,  # dataset declares no cluster column" in rigor_none
        assert "school_ids=test_school_ids" not in rigor_none

    def test_writer_yaml_on_disk_is_untouched_and_substituted_in_memory(
        self, tmp_path: Path
    ) -> None:
        config = {"paths": {"agent_prompts": str(ROOT / "agent_prompts")}}
        hw = load_prompt("writer", config, "prediction", dataset="hsls09_public")
        raw_disk = yaml.safe_load(
            (ROOT / "agent_prompts" / "writer.yaml").read_text(encoding="utf-8")
        )
        assert hw["system_prompt"] == raw_disk["system_prompt"]

        reg = _make_registry(display_name="Survey 2022", cluster_id="school_code")
        folder, record = _activate_folder(tmp_path, reg)
        with rr.activated(folder, record):
            gen = load_prompt("writer", config, "prediction", dataset="gen_demo")
        assert gen["system_prompt"] != raw_disk["system_prompt"]
        assert "\\varname{study_var}" in gen["system_prompt"]
        _assert_clean(gen["system_prompt"], "load_prompt:writer:prediction")
