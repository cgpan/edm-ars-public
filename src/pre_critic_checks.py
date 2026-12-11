"""Deterministic pre-Critic validation checks for EDM-ARS.

Inspired by AutoResearchClaw health.py: a fast, zero-LLM validation layer that
catches obvious pipeline failures before the expensive Critic (Opus) call is made.

If critical failures are found, the Orchestrator can short-circuit and synthesise a
REVISE/ABORT review_report without burning an Opus API call.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class CheckFailure:
    check_id: str
    severity: str  # "critical" | "major"
    message: str
    target_agent: str  # "ProblemFormulator" | "DataEngineer" | "Analyst"


@dataclass
class PreCriticResult:
    failures: list[CheckFailure] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(f.severity == "critical" for f in self.failures)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.failures if f.severity == "critical")

    @property
    def major_count(self) -> int:
        return sum(1 for f in self.failures if f.severity == "major")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_SUPPORTED_TASK_TYPES: frozenset[str] = frozenset({"prediction", "causal_soo", "causal_itr", "causal_did", "psychometrics"})


def run_pre_critic_checks(
    ctx: object,
    output_dir: str,
    task_type: str = "prediction",
) -> PreCriticResult:
    """Run all deterministic pre-Critic checks and return a :class:`PreCriticResult`.

    Parameters
    ----------
    ctx:
        The ``PipelineContext`` object (typed as ``object`` to avoid circular import).
        Must expose ``.research_spec``, ``.results_object``, and ``.data_report`` attrs.
    output_dir:
        Absolute path to the run's output directory.
    task_type:
        Phase 3b.6 / 6.2 — gates which structural checks fire. Prediction-
        specific checks (SHAP figures, top_features, all_models, subgroup
        AUC) are skipped under ``task_type='causal_soo'`` because the
        causal pipeline does not produce those artifacts. Universal checks
        (target leakage in train_X, data_report.validation_passed) fire
        regardless of task type.

    Raises
    ------
    ValueError
        If ``task_type`` is not in :data:`_SUPPORTED_TASK_TYPES`. We fail
        loudly rather than silently running the prediction-shaped checks
        for unknown types — the prior implicit fall-through is exactly
        what produced 3b.5's F-PRECRITIC-PREDICTION pollution.
    """
    if task_type not in _SUPPORTED_TASK_TYPES:
        raise ValueError(
            f"run_pre_critic_checks: unknown task_type {task_type!r}. "
            f"Supported: {sorted(_SUPPORTED_TASK_TYPES)}. "
            f"Add a structural-check policy for the new task type rather "
            f"than falling through to prediction-shaped checks."
        )
    result = PreCriticResult()

    # Universal checks (run for every task type)
    _check_outcome_not_in_train_x(ctx, output_dir, result)
    _check_data_report_validation_passed(ctx, result)
    _check_research_question_is_answered(ctx, result)
    _check_declared_analyses_ran(ctx, result)

    if task_type == "prediction":
        # Prediction-shaped structural checks: model battery + SHAP +
        # top_features + subgroup AUC. None of these apply to causal
        # output; they fire as false-positive [major] issues under
        # causal_soo (per 3b.5 evidence — F-PRECRITIC-PREDICTION).
        _check_model_count(ctx, result)
        _check_required_figures(output_dir, result)
        _check_top_features_present(ctx, result)
        _check_subgroup_performance_present(ctx, result)
    elif task_type == "psychometrics":
        # Measurement runs: no split/refuter/model-battery checks; the
        # psychometrics-measurement-protocol skill carries the critic
        # rows (psy_01..). No structural pre-checks yet.
        pass
    elif task_type == "causal_did":
        # DiD has no propensity model -> the DoWhy refuter contract
        # (pcc_c01) does not apply; the M8 helpers carry their own
        # placebo probe. No causal_did-specific structural checks yet.
        pass
    elif task_type in ("causal_soo", "causal_itr"):
        # 3b.6 deliberately ran NO causal-specific structural checks.
        # V4 Arc H (3b.23.7) adds the first one: the refuter-attempt
        # assertion (pcc_c01), after 3b.23.5 shipped a paper whose
        # sensitivity package silently omitted the mandatory DoWhy
        # refuters. The fuller causal pre-critic checklist
        # (F-CAUSAL-PRECRITIC: balance, positivity, estimand gates)
        # remains future work — the Critic carries that load via the
        # injected G1-G5 + D1 skills.
        _check_refuters_attempted(ctx, result)

    return result


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


#: Phrases in a research question that COMMIT the paper to a specific
#: analysis, mapped to the evidence that analysis leaves behind.
#:
#: A9. The ordinal-attainment paper's entire premise was whether modelling
#: attainment as ordered beats treating it as nominal. No ordinal model
#: was ever fitted -- no proportional-odds, no ordinal forest -- and LSAR
#: scored it 2/10 on Methodological Rigor and rejected it. Two other
#: papers showed the same pattern more mildly: a stated
#: incremental-validity test that was never directly implemented, and no
#: nested-model comparison.
#:
#: Deliberately short. Each entry is a phrase whose presence makes a
#: specific claim the reader will expect to see supported, paired with
#: keys or substrings that show the work was actually done. Vague phrases
#: are NOT listed: a check that fires on "explore" or "examine" would be
#: noise, and noise is how a check gets ignored.
_RQ_COMMITMENTS: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        # "ordinal ITEMS" describes the scale, it does not promise an ordinal
        # MODEL. Only an explicit ordinal-modelling promise counts (a bare
        # "ordinal" aborted a psychometrics cell whose locked battery had no
        # ordinal model to run).
        (
            "ordinal model",
            "ordinal regression",
            "ordinal forest",
            "ordinal outcome",
            "as an ordinal",
            "ordered categor",
            "proportional odds",
            "ordered logit",
        ),
        (
            "ordinal",
            "proportional_odds",
            "polr",
            "ordered",
            # PSY-02/PSY-04: a graded-response (IRM) calibration IS the
            # ordinal analysis for Likert items; the psychometrics results key
            # it as P4_grm with discriminations/thresholds, which the old
            # evidence vocabulary did not recognise. The ELS calibration cell
            # aborted pre-Critic on the word "ordinal" in its own RQ while the
            # GRM had in fact been fitted.
            "grm",
            "graded_response",
            "graded-response",
            "discrimination",
            "thresholds",
            "item_parameters",
        ),
        "an ordinal model (proportional-odds, ordinal forest or graded-response)",
    ),
    (
        ("above and beyond", "over and above", "incremental valid",
         "incremental predictive", "beyond baseline"),
        ("incremental_validity", "nested_model", "delta_auc"),
        "an incremental-validity / nested-model comparison",
    ),
    (
        ("mediat",),
        ("mediation", "indirect_effect"),
        "a mediation analysis",
    ),
    (
        ("moderat", "interaction effect", "varies by", "vary by"),
        ("moderation", "interaction", "subgroup_heterogeneity",
         "subgroup_performance"),
        "a moderation / interaction analysis",
    ),
    (
        ("calibrat",),
        (
            "calibration",
            "p4_grm",
            "psy_grm",
            "irt_grm",
            "graded_response",
            "graded-response",
        ),
        "a calibration analysis",
    ),
)


def _check_research_question_is_answered(
    ctx: object, result: PreCriticResult
) -> None:
    """pcc_07 (critical): the analysis must contain the test the RQ promises.

    This is the single largest driver of low rigor scores that is
    genuinely the system's fault. A paper whose central question is never
    tested still compiles, still scores, and still reads fluently -- the
    absence is invisible in the artifact and obvious to a reviewer.
    """
    spec = getattr(ctx, "research_spec", None) or {}
    question = str(spec.get("research_question") or "").lower()
    if not question:
        return

    results = getattr(ctx, "results_object", None) or {}
    if not isinstance(results, dict):
        return
    # Evidence may sit at any depth (results.incremental_validity,
    # results.all_models["OrdinalForest"], a key inside a sub-dict), so
    # search the serialised object rather than a fixed set of top-level
    # keys.
    try:
        haystack = json.dumps(results).lower()
    except (TypeError, ValueError):
        haystack = str(results).lower()

    for phrases, evidence_keys, description in _RQ_COMMITMENTS:
        if not any(p in question for p in phrases):
            continue
        if any(k.lower() in haystack for k in evidence_keys):
            continue
        matched = next(p for p in phrases if p in question)
        result.failures.append(
            CheckFailure(
                check_id="pcc_07",
                severity="critical",
                message=(
                    f"The research question says {matched!r}, which commits "
                    f"the paper to {description}, but no such analysis "
                    f"appears in results.json. Either run it, or change the "
                    f"research question so it does not promise a test the "
                    f"study never performed. A paper whose central question "
                    f"is never tested reads fluently and is rejected on "
                    f"rigor."
                ),
                target_agent="Analyst",
            )
        )


def _check_declared_analyses_ran(ctx: object, result: PreCriticResult) -> None:
    """pcc_08 (major): every analysis the spec DECLARES must appear in results.

    pcc_07 guesses the required analysis from the research question's wording.
    That is a heuristic on prose, and run_20261031_145326 showed both edges of
    it: it caught a real omission, and it caught it only after the Analyst had
    already run, so the run had to abort.

    This check closes the contract the other way round. A spec may declare a
    required_analyses list; each name is looked for in the serialised results
    object, and a missing one is reported with the Analyst as its target so a
    caller can re-run rather than abort.

    Optional by design: a spec that declares nothing changes nothing, which is
    every spec written before this existed.
    """
    spec = getattr(ctx, "research_spec", None) or {}
    declared = spec.get("required_analyses")
    if not isinstance(declared, list) or not declared:
        return
    results = getattr(ctx, "results_object", None) or {}
    if not isinstance(results, dict):
        return
    try:
        blob = json.dumps(results, default=str).lower()
    except (TypeError, ValueError):
        return
    missing = [
        str(name)
        for name in declared
        if str(name).strip() and str(name).strip().lower() not in blob
    ]
    if not missing:
        return
    result.failures.append(
        CheckFailure(
            check_id="pcc_08",
            severity="major",
            message=(
                "research_spec.required_analyses declares "
                + ", ".join(missing)
                + " but results.json contains no such analysis. The spec "
                "promised it; either the Analyst runs it or the spec drops it. "
                "A declared analysis that never ran is the same defect pcc_07 "
                "detects from prose, caught before the wording is the only "
                "evidence."
            ),
            target_agent="Analyst",
        )
    )


def _check_refuters_attempted(ctx: object, result: PreCriticResult) -> None:
    """pcc_c01 (major, causal_soo only): DoWhy refuters must be ATTEMPTED.

    The causal-sensitivity-unmeasured-confounding skill makes refuter
    invocation unconditional: ``sensitivity.dowhy_refuters`` must exist
    with at least two refuter entries, each carrying a ``status`` field
    ("ran" or "failed"). Failure is acceptable when documented
    (fallback), silence is not (F-3b23.5 shipped a paper with the key
    absent entirely; 3b.19's healthy shape has per-refuter dicts with
    status="ran").
    """
    results = getattr(ctx, "results_object", None) or {}
    sensitivity = results.get("sensitivity") or {}
    refuters = (
        sensitivity.get("dowhy_refuters")
        if isinstance(sensitivity, dict)
        else None
    )

    def _fail(message: str) -> None:
        result.failures.append(
            CheckFailure(
                check_id="pcc_c01",
                severity="major",
                message=message,
                target_agent="Analyst",
            )
        )

    if not isinstance(refuters, dict) or not refuters:
        _fail(
            "sensitivity.dowhy_refuters is absent or empty — the DoWhy "
            "refuters were never attempted. Refuter invocation is "
            "unconditional for causal_soo (attempt-and-document; a "
            "documented failure is acceptable, silence is not). See "
            "causal-sensitivity-unmeasured-confounding §Refuter "
            "execution status contract."
        )
        return

    entries = {
        name: entry
        for name, entry in refuters.items()
        if isinstance(entry, dict)
    }
    if len(entries) < 2:
        _fail(
            f"sensitivity.dowhy_refuters has {len(entries)} refuter "
            f"entry(ies); the skill requires at least two refuters "
            f"attempted (e.g. random_common_cause + "
            f"placebo_treatment_refuter)."
        )
        return

    missing_status = [
        name
        for name, entry in entries.items()
        if entry.get("status") not in ("ran", "failed")
    ]
    if missing_status:
        _fail(
            f"Refuter entry(ies) {missing_status} lack a valid status "
            f"('ran' | 'failed') — attempts must be documented with "
            f"their outcome; a failed refuter records status='failed' "
            f"plus the error text."
        )


def _check_outcome_not_in_train_x(
    ctx: object, output_dir: str, result: PreCriticResult
) -> None:
    """pcc_01 (critical): outcome variable must NOT appear as a column in train_X.csv."""
    spec = getattr(ctx, "research_spec", None) or {}
    outcome = spec.get("outcome_variable", "")
    if not outcome:
        return

    train_x_path = os.path.join(output_dir, "train_X.csv")
    if not os.path.exists(train_x_path):
        return  # Missing file is caught by DataEngineer validation; not duplicated here

    try:
        with open(train_x_path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            headers = next(reader, [])
        if outcome in headers:
            result.failures.append(
                CheckFailure(
                    check_id="pcc_01",
                    severity="critical",
                    message=(
                        f"Outcome variable '{outcome}' found as a column in train_X.csv "
                        "— confirmed target leakage."
                    ),
                    target_agent="DataEngineer",
                )
            )
    except OSError:
        pass  # Can't read file — not a pre-critic error, pipeline will surface it


def _check_model_count(ctx: object, result: PreCriticResult) -> None:
    """pcc_02 (major): results.json must have at least 4 individual models."""
    results = getattr(ctx, "results_object", None) or {}
    all_models: dict = results.get("all_models") or {}
    # StackingEnsemble is not an individual model
    stacking_keys = {k for k in all_models if "stack" in k.lower()}
    individual_count = len(all_models) - len(stacking_keys)
    if individual_count == 0:
        # Not "too few models" -- the analysis did not happen. A REVISE
        # here spends its cycles and then writes an UNVERIFIED paper about
        # an empty results object, which is the artifact this whole guard
        # exists to prevent. Nothing downstream can rescue it, so it is
        # critical and the run stops.
        result.failures.append(
            CheckFailure(
                check_id="pcc_02",
                severity="critical",
                message=(
                    "No individual models are present in results.json. The "
                    "analysis stage produced no trained models at all, so "
                    "there are no results to report on."
                ),
                target_agent="Analyst",
            )
        )
    elif individual_count < 4:
        result.failures.append(
            CheckFailure(
                check_id="pcc_02",
                severity="major",
                message=(
                    f"Only {individual_count} individual model(s) found in results.json "
                    "(minimum 4 required: LR, RF, XGBoost, ElasticNet, MLP)."
                ),
                target_agent="Analyst",
            )
        )


def _check_required_figures(output_dir: str, result: PreCriticResult) -> None:
    """pcc_03 (major): shap_summary.png and shap_importance.png must exist."""
    for fig in ("shap_summary.png", "shap_importance.png"):
        if not os.path.exists(os.path.join(output_dir, fig)):
            result.failures.append(
                CheckFailure(
                    check_id="pcc_03",
                    severity="major",
                    message=f"Required figure '{fig}' not found in output directory — SHAP may not have completed.",
                    target_agent="Analyst",
                )
            )


def _check_top_features_present(ctx: object, result: PreCriticResult) -> None:
    """pcc_04 (major): results.json.top_features must not be empty."""
    results = getattr(ctx, "results_object", None) or {}
    if not results.get("top_features"):
        result.failures.append(
            CheckFailure(
                check_id="pcc_04",
                severity="major",
                message="results.json.top_features is empty — SHAP feature importance analysis did not complete.",
                target_agent="Analyst",
            )
        )


def _check_subgroup_performance_present(ctx: object, result: PreCriticResult) -> None:
    """pcc_05 (major): every declared protected attribute must be reported.

    Emptiness was the only thing checked, so a run that reported two of
    three declared attributes passed. That is what happened live: the spec
    declared [X1SEX, X1RACE, X1SES], the DataEngineer wrote a
    test_protected.csv containing only X1RACE and X1SES, and the gender
    analysis was skipped with a warning nobody had to act on. The paper
    can still say subgroup analysis was conducted for protected
    attributes, which is the kind of claim that must not be able to go
    quietly half-true.
    """
    results = getattr(ctx, "results_object", None) or {}
    reported = results.get("subgroup_performance") or {}
    if not reported:
        result.failures.append(
            CheckFailure(
                check_id="pcc_05",
                severity="major",
                message="results.json.subgroup_performance is empty — subgroup analysis did not run.",
                target_agent="Analyst",
            )
        )
        return

    spec = getattr(ctx, "research_spec", None) or {}
    declared = spec.get("subgroup_analyses") or []
    missing = [attr for attr in declared if attr not in reported]
    if missing:
        result.failures.append(
            CheckFailure(
                check_id="pcc_05",
                severity="major",
                message=(
                    "research_spec.subgroup_analyses declares "
                    f"{sorted(declared)} but results.json.subgroup_performance "
                    f"reports only {sorted(reported)}. Missing: {sorted(missing)}. "
                    "Every declared protected attribute must be carried into "
                    "test_protected.csv and reported, or the fairness claim is "
                    "only partly supported."
                ),
                target_agent="DataEngineer",
            )
        )


def _check_data_report_validation_passed(ctx: object, result: PreCriticResult) -> None:
    """pcc_06 (critical): data_report.validation_passed must be True."""
    report = getattr(ctx, "data_report", None) or {}
    # If validation_passed is explicitly False (not just missing), flag it
    if report.get("validation_passed") is False:
        warnings_preview = str(report.get("warnings", []))[:200]
        result.failures.append(
            CheckFailure(
                check_id="pcc_06",
                severity="critical",
                message=(
                    f"data_report.validation_passed=False. "
                    f"Warnings: {warnings_preview}"
                ),
                target_agent="DataEngineer",
            )
        )
