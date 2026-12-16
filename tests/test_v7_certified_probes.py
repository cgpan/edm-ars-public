"""Offline unit & synthetic-frame tests for V7 M3.2 Certified Probes, Diagnostics Self-Heal, and Adaptive Investigator."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.agents.investigator import (
    PROBES_FILENAME,
    SELF_HEAL_FILENAME,
    AdaptiveInvestigator,
    DiagnosticsAgent,
    run_adaptive_investigator,
    run_diagnostics_self_heal,
)
from src.certified_probes import (
    apply_certified_recovery_action,
    detect_diagnostic_anomalies,
    run_certified_probe,
)
from src.claim_ledger import compile_claim_ledger
from src.context import PipelineContext


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_causal_dir(tmp_path: Path, *, with_collinear: bool = False, with_nan: bool = False) -> tuple[Path, dict]:
    rng = np.random.default_rng(42)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    sex = rng.integers(0, 2, size=n)
    logits = 0.6 * x1 - 0.3 * x2 + 0.2 * sex
    prob = 1.0 / (1.0 + np.exp(-logits))
    t = (rng.uniform(size=n) < prob).astype(int)
    y = 0.5 + 0.4 * t + 0.3 * x1 + 0.2 * x2 + 0.25 * t * (x1 > 0) + rng.normal(0, 0.5, size=n)
    clusters = np.repeat(np.arange(40), n // 40)

    data: dict[str, Any] = {
        "T": t,
        "Y": y,
        "X1": x1,
        "X2": x2,
        "SEX": sex,
        "_school_id": clusters,
    }
    if with_collinear:
        data["DUP_X1"] = x1 * 2.0
        data["RARE_DUMMY"] = np.concatenate([np.ones(2), np.zeros(n - 2)])
    if with_nan:
        bad = x2.copy()
        bad[0] = np.nan
        data["BAD_COV"] = bad

    df = pd.DataFrame(data)
    frame_path = tmp_path / "analysis_frame.csv"
    df.to_csv(frame_path, index=False)
    meta = {
        "treatment_col": "T",
        "outcome_col": "Y",
        "columns": list(df.columns),
        "n": n,
        "sha256": _sha256(frame_path),
    }
    (tmp_path / "analysis_frame.json").write_text(json.dumps(meta), encoding="utf-8")
    spec = {
        "task_type": "causal_soo",
        "treatment": "T",
        "outcome": "Y",
        "adjustment_set": [c for c in df.columns if c not in ("T", "Y", "_school_id")],
        "rule_covariates": ["X1", "X2", "SEX"],
        "primary_method": "M2",
        "secondary_methods": ["M1", "M3"],
        "target_estimand_hint": "ATT",
    }
    return tmp_path, spec


def _make_psy_dir(tmp_path: Path) -> tuple[Path, dict]:
    rng = np.random.default_rng(7)
    n = 300
    f1 = rng.normal(size=n)
    f2 = 0.4 * f1 + math.sqrt(1 - 0.16) * rng.normal(size=n)
    group = rng.choice(["Female", "Male"], size=n)
    g_shift = (group == "Male").astype(float) * 0.6

    def _to_likert(z: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(z, [-1.0, 0.0, 1.0]) + 1, 1, 4)

    df = pd.DataFrame(
        {
            "I1": _to_likert(0.8 * f1 + rng.normal(0, 0.5, n)),
            "I2": _to_likert(0.75 * f1 + rng.normal(0, 0.5, n)),
            "I3": _to_likert(0.8 * f1 + g_shift + rng.normal(0, 0.5, n)),  # strong intercept DIF
            "I4": _to_likert(0.75 * f2 + rng.normal(0, 0.5, n)),
            "I5": _to_likert(0.8 * f2 + rng.normal(0, 0.5, n)),
            "I6": _to_likert(0.2 * f1 + rng.normal(0, 1.0, n)),  # weak item
            "SEX": group,
        }
    )
    (tmp_path / "items_analytic.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    spec = {
        "task_type": "psychometrics",
        "scale_name": "Math Confidence",
        "item_columns": ["I1", "I2", "I3", "I4", "I5", "I6"],
        "reverse_items": ["I4", "I5"],
        "grouping_vars": ["SEX"],
        "factor_model": "F =~ I1 + I2 + I3 + I4 + I5 + I6",
    }
    return tmp_path, spec


def _make_pred_dir(tmp_path: Path) -> tuple[Path, dict, dict]:
    rng = np.random.default_rng(99)
    n_tr, n_te = 400, 200
    X_tr = pd.DataFrame(
        {
            "MATH": rng.normal(size=n_tr),
            "SES": rng.normal(size=n_tr),
            "ENG": rng.normal(size=n_tr),
        }
    )
    X_te = pd.DataFrame(
        {
            "MATH": rng.normal(size=n_te),
            "SES": rng.normal(size=n_te),
            "ENG": rng.normal(size=n_te),
        }
    )
    p_tr = 1.0 / (1.0 + np.exp(-(-1.8 + 1.4 * X_tr["MATH"] + 0.5 * X_tr["SES"])))
    p_te = 1.0 / (1.0 + np.exp(-(-1.8 + 1.4 * X_te["MATH"] + 0.5 * X_te["SES"])))
    y_tr = (rng.uniform(size=n_tr) < p_tr).astype(int)
    y_te = (rng.uniform(size=n_te) < p_te).astype(int)

    X_tr.to_csv(tmp_path / "train_X.csv", index=False)
    X_te.to_csv(tmp_path / "test_X.csv", index=False)
    pd.DataFrame({"y": y_tr}).to_csv(tmp_path / "train_y.csv", index=False)
    pd.DataFrame({"y": y_te}).to_csv(tmp_path / "test_y.csv", index=False)

    # Deliberately slightly miscalibrated probabilities for recalibration test
    p_pred = np.clip(p_te ** 0.7, 0.01, 0.99)
    results = {
        "best_model": "LogisticRegression",
        "best_metric_value": 0.81,
        "calibration": {"ece": 0.08, "brier": 0.16, "base_rate": float(y_te.mean())},
        "top_features": [
            {"feature": "MATH", "shap_mean_abs": 0.65},
            {"feature": "SES", "shap_mean_abs": 0.20},
            {"feature": "ENG", "shap_mean_abs": 0.05},
        ],
        "test_predictions": {
            "y_true": y_te.tolist(),
            "models": {"LogisticRegression": p_pred.tolist()},
        },
    }
    spec = {"task_type": "prediction", "outcome_variable": "y"}
    return tmp_path, spec, results


import math  # noqa: E402


class TestCertifiedProbesAllFamilies:
    def test_causal_tighter_caliper_reuses_engine_propensity_scores(self, tmp_path: Path) -> None:
        from src import analysis_engine as eng

        out_dir, spec = _make_causal_dir(tmp_path)
        frame = pd.read_csv(out_dir / "analysis_frame.csv")
        plan_dict = {
            "estimand": "ATT",
            "treatment": "T",
            "outcome": "Y",
            "covariates": ["X1", "X2", "SEX"],
            "population": "analytic",
            "random_state": 42,
        }
        (out_dir / "engine_plan.json").write_text(
            json.dumps({"plan": plan_dict}),
            encoding="utf-8",
        )
        # Match engine's exact kept population so persisted propensity_scores align 1:1
        plan = eng.CausalPlan(**plan_dict)
        X_all = frame[["X1", "X2", "SEX"]].to_numpy(dtype=float)
        T_all = frame["T"].to_numpy(dtype=int)
        pop = eng.population(frame, plan, X_all, T_all)
        t_kept = T_all[pop.keep]
        ps_tr = np.linspace(0.35, 0.75, int((t_kept == 1).sum())).tolist()
        ps_co = np.linspace(0.25, 0.65, int((t_kept == 0).sum())).tolist()
        (out_dir / "engine_results.json").write_text(
            json.dumps({"propensity_scores": {"treated": ps_tr, "comparison": ps_co}}),
            encoding="utf-8",
        )
        out = run_certified_probe(
            "causal_tighter_caliper",
            output_dir=str(out_dir),
            research_spec=spec,
            results_object={},
        )
        assert out["status"] == "ok"
        assert out["metrics"]["baseline_point_estimate"] is not None
        assert out["metrics"]["caliper_ps"] > 0
        assert out["metrics"]["baseline_caliper_ps"] > out["metrics"]["caliper_ps"]
        # Verify caliper_ps matches 0.10 * std(persisted ps) to 4 decimals
        persisted_ps = np.empty(len(t_kept), dtype=float)
        persisted_ps[t_kept == 1] = ps_tr
        persisted_ps[t_kept == 0] = ps_co
        assert abs(out["metrics"]["caliper_ps"] - round(0.10 * float(np.std(persisted_ps)), 4)) <= 1e-4

    def test_causal_soo_all_four_probes(self, tmp_path: Path) -> None:
        out_dir, spec = _make_causal_dir(tmp_path)
        results = {
            "balance_diagnostics": {"M2": {"post_adjustment_smd": {"X1": 0.14, "X2": 0.02, "SEX": 0.01}}}
        }
        for pid in (
            "causal_tighter_caliper",
            "causal_overlap_trim_comparison",
            "causal_covariate_subset_sensitivity",
            "causal_subgroup_att_stratification",
        ):
            res = run_certified_probe(
                pid, output_dir=str(out_dir), research_spec=spec, results_object=results
            )
            assert res["status"] == "ok", f"{pid} failed: {res}"
            assert res["role"] == "adaptive_sensitivity"
            assert res["headline_eligible"] is False
            assert len(res["metrics"]) >= 3

    def test_causal_itr_all_three_probes(self, tmp_path: Path) -> None:
        out_dir, spec = _make_causal_dir(tmp_path)
        spec["task_type"] = "causal_itr"
        for pid in (
            "itr_alt_tree_depth",
            "itr_continuous_vs_binary_split",
            "itr_subgroup_value_decomposition",
        ):
            res = run_certified_probe(
                pid, output_dir=str(out_dir), research_spec=spec, results_object={}
            )
            assert res["status"] == "ok", f"{pid} failed: {res}"
            assert res["role"] == "adaptive_sensitivity"
            assert res["headline_eligible"] is False
            assert len(res["metrics"]) >= 4

    def test_psychometrics_all_three_probes(self, tmp_path: Path) -> None:
        out_dir, spec = _make_psy_dir(tmp_path)
        for pid in (
            "psy_two_factor_cfa",
            "psy_partial_scalar_invariance",
            "psy_item_drop_reliability",
        ):
            res = run_certified_probe(
                pid, output_dir=str(out_dir), research_spec=spec, results_object={}
            )
            assert res["status"] == "ok", f"{pid} failed: {res}"
            assert res["role"] == "adaptive_sensitivity"
            assert res["headline_eligible"] is False
            assert len(res["metrics"]) >= 4
        # Verify item-drop detects weak item I6
        drop_res = run_certified_probe(
            "psy_item_drop_reliability", output_dir=str(out_dir), research_spec=spec, results_object={}
        )
        assert drop_res["params"]["weakest_item"] == "I6"

    def test_prediction_subgroup_anomaly_ignores_non_estimable_cells(self, tmp_path: Path) -> None:
        results = {
            "subgroup_performance": {
                "X1RACE": {
                    "SmallA": {"n": 27, "n_positive": 3, "estimable": False, "auc": 0.51},
                    "SmallB": {"n": 335, "n_positive": 6, "estimable": False, "auc": 0.89},
                    "Est1": {"n": 390, "n_positive": 31, "estimable": True, "auc": 0.7124},
                    "Est2": {"n": 284, "n_positive": 13, "estimable": True, "auc": 0.8616},
                }
            }
        }
        anoms = detect_diagnostic_anomalies(
            task_type="prediction",
            results_object=results,
            research_spec={"task_type": "prediction"},
        )
        sg = [a for a in anoms if a["anomaly_id"] == "subgroup_auc_gap_X1RACE"]
        assert len(sg) == 1
        assert abs(sg[0]["value"] - 0.1492) < 1e-4

    def test_prediction_all_three_probes(self, tmp_path: Path) -> None:
        out_dir, spec, results = _make_pred_dir(tmp_path)
        for pid in (
            "pred_feature_group_ablation",
            "pred_recalibration_brier",
            "pred_threshold_sensitivity_sweep",
        ):
            res = run_certified_probe(
                pid, output_dir=str(out_dir), research_spec=spec, results_object=results
            )
            assert res["status"] == "ok", f"{pid} failed: {res}"
            assert res["role"] == "adaptive_sensitivity"
            assert res["headline_eligible"] is False
            assert len(res["metrics"]) >= 4
        # Ablating MATH should meaningfully reduce AUC
        ab = run_certified_probe(
            "pred_feature_group_ablation", output_dir=str(out_dir), research_spec=spec, results_object=results
        )
        assert ab["metrics"]["delta_auc"] < 0.0

    def test_unknown_probe_rejected_cleanly(self, tmp_path: Path) -> None:
        res = run_certified_probe(
            "exec_arbitrary_code",
            output_dir=str(tmp_path),
            research_spec={"task_type": "prediction"},
            results_object={},
        )
        assert res["status"] == "error"
        assert "Unknown certified probe_id" in res["error"]


class TestAnomalyTriggersAndRecoveryActions:
    def test_anomaly_detectors_fire_across_all_families(self) -> None:
        # Causal SOO
        a_soo = detect_diagnostic_anomalies(
            task_type="causal_soo",
            results_object={
                "balance_diagnostics": {"M2": {"post_adjustment_smd": {"X1SES": 0.16}}},
                "engine": {"method_disagreements": [{"method": "M3", "standard_errors": 2.8}]},
            },
        )
        ids_soo = {a["anomaly_id"] for a in a_soo}
        assert "post_smd_imbalance" in ids_soo
        assert "estimator_disagreement" in ids_soo

        # Causal ITR
        a_itr = detect_diagnostic_anomalies(
            task_type="causal_itr",
            results_object={
                "estimates": {
                    "M6": {"share_treated_by_rule": 0.96},
                    "M7": {"value_gain_vs_best_constant": -0.002, "gain_ci_lower": -0.005, "gain_ci_upper": 0.001},
                }
            },
        )
        assert any(a["anomaly_id"] == "degenerate_or_null_policy_tree" for a in a_itr)

        # Psychometrics
        a_psy = detect_diagnostic_anomalies(
            task_type="psychometrics",
            results_object={
                "measurement_results": {
                    "P3_cfa": {"fit_robust": {"rmsea.robust": 0.11, "cfi.robust": 0.91}},
                    "P6_invariance": {"X1SEX": {"highest_level_held": "metric"}},
                },
                "dif_flagged_items": ["I3"],
            },
        )
        ids_psy = {a["anomaly_id"] for a in a_psy}
        assert "cfa_misfit" in ids_psy
        assert "invariance_below_scalar_X1SEX" in ids_psy
        assert "dif_items_flagged" in ids_psy

        # Prediction
        a_pred = detect_diagnostic_anomalies(
            task_type="prediction",
            results_object={
                "calibration": {"ece": 0.07, "base_rate": 0.04},
                "top_features": [{"feature": "A", "shap_mean_abs": 0.8}, {"feature": "B", "shap_mean_abs": 0.2}],
            },
        )
        ids_pred = {a["anomaly_id"] for a in a_pred}
        assert "calibration_drift" in ids_pred
        assert "class_imbalance_threshold_sensitivity" in ids_pred
        assert "dominant_feature_concentration" in ids_pred

    def test_recovery_actions_prune_collinear_and_missing_and_overlap(self, tmp_path: Path) -> None:
        out_dir, spec = _make_causal_dir(tmp_path, with_collinear=True, with_nan=True)

        # 1. Drop missing covariate
        r1 = apply_certified_recovery_action(
            "drop_sparse_missing_covariates", output_dir=str(out_dir), research_spec=spec
        )
        assert r1["applied"] is True
        assert "BAD_COV" in r1["dropped_columns"]
        assert "BAD_COV" not in r1["updated_spec"]["adjustment_set"]

        # 2. Prune collinear & near-constant nuisance dummies
        r2 = apply_certified_recovery_action(
            "prune_collinear_nuisance_dummies",
            output_dir=str(out_dir),
            research_spec=r1["updated_spec"],
        )
        assert r2["applied"] is True
        assert "DUP_X1" in r2["dropped_columns"]
        assert "RARE_DUMMY" in r2["dropped_columns"]
        # Protected columns remain untouched
        repaired_df = pd.read_csv(out_dir / "analysis_frame.csv")
        assert {"T", "Y", "_school_id"}.issubset(repaired_df.columns)

        # 3. Fallback overlap [0.05, 0.95]
        r3 = apply_certified_recovery_action(
            "fallback_overlap_05_95", output_dir=str(out_dir), research_spec=r2["updated_spec"]
        )
        assert r3["applied"] is True
        assert r3["updated_spec"]["overlap_population"]["propensity_min"] == 0.05
        assert r3["updated_spec"]["overlap_population"]["propensity_max"] == 0.95


class _StubDiagnosticsAgent(DiagnosticsAgent):
    responses: list[str] = []
    seen_stages: list[str] = []

    def __init__(self, context: Any, stage_key: str, config: dict, **kwargs: Any) -> None:
        self.ctx = context
        self.agent_name = stage_key
        self.config = config
        self._provider = "anthropic"
        self.model = "claude-haiku-5-5" if stage_key == "analyst" else "claude-sonnet-5-5"
        self.max_tokens = 1536
        self.system_prompt = ""
        self.skills = None
        self.__class__.seen_stages.append(stage_key)

    def call_llm(self, user_message: str, **kwargs: Any) -> str:
        return self.__class__.responses.pop(0)


class _StubInvestigator(AdaptiveInvestigator):
    canned_response: str = ""
    n_calls: int = 0

    def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
        self.ctx = context
        self.agent_name = "investigator"
        self.config = config
        self._provider = "anthropic"
        self.model = "claude-sonnet-5-5"
        self.max_tokens = 1536
        self.system_prompt = ""
        self.skills = None

    def call_llm(self, user_message: str, **kwargs: Any) -> str:
        self.__class__.n_calls += 1
        return self.__class__.canned_response


class TestDiagnosticsSelfHealAndInvestigatorFlow:
    def test_diagnostics_self_heal_escalates_haiku_to_sonnet_and_recovers(self, tmp_path: Path) -> None:
        out_dir, spec = _make_causal_dir(tmp_path, with_collinear=True)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="dummy.csv",
            output_dir=str(out_dir),
            task_type="causal_soo",
        )
        ctx.research_spec = spec
        ctx.primary_analysis_failed = True
        cfg = {"v7": {"enabled": True, "adaptive_investigator": {"enabled": True, "max_heal_turns": 2}}}

        _StubDiagnosticsAgent.seen_stages = []
        _StubDiagnosticsAgent.responses = [
            # Turn 1 (analyst/Haiku): tries drop_sparse_missing_covariates (no NaNs -> applied=False)
            json.dumps({"diagnosis": "maybe missing", "action_id": "drop_sparse_missing_covariates", "params": {}}),
            # Turn 2 (investigator/Sonnet escalation): prunes collinear nuisance dummies -> recovers!
            json.dumps({"diagnosis": "rank deficiency", "action_id": "prune_collinear_nuisance_dummies", "params": {}}),
        ]

        def _fake_re_adopt(res: dict[str, Any]) -> dict[str, Any]:
            ctx.primary_analysis_failed = False
            return {**res, "engine": {"status": "ok"}, "estimates": {"M2": {"point_estimate": 0.41}}}

        healed, report = run_diagnostics_self_heal(
            ctx=ctx,
            config=cfg,
            results_object={"engine": {"status": "error", "error": "singular matrix"}},
            re_adopt_fn=_fake_re_adopt,
            diagnostics_cls=_StubDiagnosticsAgent,
        )
        assert report["triggered"] is True
        assert report["recovered"] is True
        assert report["n_turns"] == 2
        assert _StubDiagnosticsAgent.seen_stages == ["analyst", "investigator"]
        assert healed["engine"]["status"] == "ok"
        assert (out_dir / SELF_HEAL_FILENAME).is_file()

    def test_investigator_skips_with_zero_llm_calls_when_clean(self, tmp_path: Path) -> None:
        out_dir, spec = _make_causal_dir(tmp_path)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="dummy.csv",
            output_dir=str(out_dir),
            task_type="causal_soo",
        )
        ctx.research_spec = spec
        cfg = {"v7": {"enabled": True, "adaptive_investigator": {"enabled": True}}}
        _StubInvestigator.n_calls = 0

        results = {
            "estimates": {"M2": {"point_estimate": 0.40, "se": 0.05}},
            "balance_diagnostics": {"M2": {"post_adjustment_smd": {"X1": 0.02, "X2": 0.01}}},
            "positivity_diagnostics": {"extreme_tail_fraction": 0.01},
        }
        updated, rec = run_adaptive_investigator(
            ctx=ctx,
            config=cfg,
            results_object=results,
            investigator_cls=_StubInvestigator,
        )
        assert _StubInvestigator.n_calls == 0
        assert rec["status"] == "no_anomalies_triggered"
        assert updated["adaptive_probes"]["probes"] == {}

    def test_investigator_caps_at_two_probes_preserves_primary_and_compiles_claim_cards(
        self, tmp_path: Path
    ) -> None:
        out_dir, spec = _make_causal_dir(tmp_path)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="dummy.csv",
            output_dir=str(out_dir),
            task_type="causal_soo",
        )
        ctx.research_spec = spec
        cfg = {"v7": {"enabled": True, "adaptive_investigator": {"enabled": True, "max_probes": 2}}}
        _StubInvestigator.n_calls = 0
        # LLM tries 1 hallucinated probe + 3 valid probes -> must drop hallucinated & cap at 2!
        _StubInvestigator.canned_response = json.dumps(
            {
                "rationale": "Imbalance on X1 warrants tighter caliper and overlap trim comparison.",
                "selected_probes": [
                    {"probe_id": "hallucinated_probe", "reason": "fake", "params": {}},
                    {"probe_id": "causal_tighter_caliper", "reason": "check 0.10 SD caliper", "params": {"caliper_sd": 0.10}},
                    {"probe_id": "causal_overlap_trim_comparison", "reason": "compare overlap bounds", "params": {}},
                    {"probe_id": "causal_covariate_subset_sensitivity", "reason": "3rd probe exceeds cap", "params": {}},
                ],
            }
        )

        primary_estimates = {"M2": {"point_estimate": 0.40, "se": 0.05, "ci_lower": 0.30, "ci_upper": 0.50}}
        results: dict[str, Any] = {
            "estimand": "ATT",
            "estimates": json.loads(json.dumps(primary_estimates)),
            "balance_diagnostics": {"M2": {"post_adjustment_smd": {"X1": 0.18, "X2": 0.02}}},
            "positivity_diagnostics": {"extreme_tail_fraction": 0.08},
        }
        updated, rec = run_adaptive_investigator(
            ctx=ctx,
            config=cfg,
            results_object=results,
            investigator_cls=_StubInvestigator,
        )
        assert _StubInvestigator.n_calls == 1
        assert rec["status"] == "ok"
        assert set(rec["probes"].keys()) == {"causal_tighter_caliper", "causal_overlap_trim_comparison"}
        # Primary estimand is 100% immutable!
        assert updated["estimates"] == primary_estimates
        assert (out_dir / PROBES_FILENAME).is_file()

        # Verify Claim Ledger compiles adaptive_probes into atomic Claim Cards with \val{} keys & prohibitions!
        ledger = compile_claim_ledger(
            research_spec=spec,
            data_report={"analytic_n": 400},
            results_object=updated,
            output_dir=str(out_dir),
        )
        probe_cards = [c for c in ledger["claims"] if c["claim_id"].startswith("CLM_PROBE_")]
        assert len(probe_cards) == 2
        caliper_card = next(c for c in probe_cards if c["claim_id"] == "CLM_PROBE_CAUSAL_TIGHTER_CALIPER")
        assert caliper_card["printed_in"] == "json_only"
        assert caliper_card["computed_facts"]["role"] == "adaptive_sensitivity"
        assert caliper_card["computed_facts"]["headline_eligible"] is False
        assert "point_estimate" in caliper_card["val_keys"]
        assert caliper_card["val_keys"]["point_estimate"] == (
            "\\val{results.adaptive_probes.probes.causal_tighter_caliper.metrics.point_estimate}"
        )
        assert any("DO NOT treat adaptive sensitivity probe" in p for p in caliper_card["explicit_prohibitions"])
