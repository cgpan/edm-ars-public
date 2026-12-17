"""FindingsMemory v2: persistent cross-run knowledge store & Scientific KG for EDM-ARS.

V7 M4.2 backward-compatible schema bump (``schema_version: "v7-findings-memory/2"``):
- Preserves the legacy ``runs`` list and ``knowledge_graph`` reader/writer so
  all existing v1 ``memory.yaml`` files and callers continue working unchanged.
- Adds ``verified_studies`` graph nodes recording structured, citable scientific
  facts (dataset, track, estimand, population, primary_estimate + CI,
  sensitivity, adaptive_probes, lsar_median, unresolved_threats,
  phase2_gap_links).
- **Fail-closed admission guard:** ONLY studies that pass fail-closed release
  (``run_status.json`` ``released == True``, ``terminal_state == "COMPLETED"``,
  ``unverified != True``) **and** Stage 6 Micro-Falsifier
  (``micro_falsifier_report.json`` ``summary.falsifier_clean == True``,
  ``total_unresolved_errors == 0``, ``any_parse_error != True``) may enter
  ``verified_studies``, preventing unverified or falsifier-dirty claims from
  polluting future runs.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

if TYPE_CHECKING:
    from src.context import PipelineContext

SCHEMA_VERSION = "v9-findings-memory/3"

VALID_KG_EDGE_TYPES: tuple[str, ...] = (
    "IDENTIFIES_METHODOLOGICAL_THREAT",
    "BENCHMARKS_ESTIMATOR",
    "CALIBRATED_FROM_DATASET",
    "SUPERSEDES_OR_EXTENDS",
)

_UNIT_TEST_RUN_ID_RE = re.compile(r"^(?:test_[a-z0-9_]+|tmp[a-z0-9]{6,})$", re.IGNORECASE)


def is_unit_test_dummy_run_id(run_id: str) -> bool:
    """Return True if *run_id* matches unit-test fixture / tempfile dummy patterns."""
    return bool(_UNIT_TEST_RUN_ID_RE.match((run_id or "").strip()))


def _is_production_memory_path(path_str: str) -> bool:
    try:
        resolved = Path(path_str).resolve()
        repo_prod = (Path(__file__).resolve().parents[1] / "findings_memory" / "memory.yaml").resolve()
        return resolved == repo_prod
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class RunEntry:
    """Snapshot of a single pipeline run, stored in findings memory."""

    run_id: str
    dataset: str
    task_type: str
    outcome_variable: str
    predictor_set: list[str]
    best_model: str
    best_metric_value: float
    primary_metric: str
    verdict: str                      # "PASS" | "REVISE" | "ABORT"
    quality_score: int | None
    top_features: list[str]           # top 5 SHAP feature names
    open_questions: list[str]         # from Critic / Writer
    research_question: str            # one-line summary
    timestamp: str                    # ISO-8601

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "task_type": self.task_type,
            "outcome_variable": self.outcome_variable,
            "predictor_set": self.predictor_set,
            "best_model": self.best_model,
            "best_metric_value": self.best_metric_value,
            "primary_metric": self.primary_metric,
            "verdict": self.verdict,
            "quality_score": self.quality_score,
            "top_features": self.top_features,
            "open_questions": self.open_questions,
            "research_question": self.research_question,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunEntry:
        return cls(
            run_id=data.get("run_id", ""),
            dataset=data.get("dataset", ""),
            task_type=data.get("task_type", "prediction"),
            outcome_variable=data.get("outcome_variable", ""),
            predictor_set=data.get("predictor_set", []),
            best_model=data.get("best_model", ""),
            best_metric_value=float(data.get("best_metric_value", 0.0) or 0.0),
            primary_metric=data.get("primary_metric", ""),
            verdict=data.get("verdict", ""),
            quality_score=data.get("quality_score"),
            top_features=data.get("top_features", []),
            open_questions=data.get("open_questions", []),
            research_question=data.get("research_question", ""),
            timestamp=data.get("timestamp", ""),
        )

    @classmethod
    def from_pipeline_context(
        cls,
        ctx: PipelineContext,
        run_id: str,
        runtime_minutes: float | None = None,
        api_cost_usd: float | None = None,
    ) -> RunEntry:
        """Build a RunEntry from a completed PipelineContext."""
        spec = ctx.research_spec or {}
        results = ctx.results_object or {}
        review = ctx.review_report or {}

        outcome_var = spec.get("outcome_variable") or spec.get("outcome") or ""
        if isinstance(outcome_var, Mapping):
            outcome_var = str(outcome_var.get("variable") or "")
        predictor_set = [
            p.get("variable", "") for p in spec.get("predictor_set", [])
            if isinstance(p, Mapping)
        ]
        research_question = spec.get("research_question", "")

        best_model = str(results.get("best_model") or "")
        raw_bmv = results.get("best_metric_value")
        best_metric_value = float(raw_bmv) if isinstance(raw_bmv, (int, float)) else 0.0
        primary_metric = str(results.get("primary_metric") or "")
        top_features = [
            f["feature"] for f in results.get("top_features", [])[:5]
            if isinstance(f, dict) and "feature" in f
        ]

        verdict = review.get("overall_verdict", "")
        quality_score = review.get("overall_quality_score")
        if isinstance(quality_score, (int, float)):
            quality_score = int(quality_score)
        else:
            quality_score = None

        # Gather open questions from Critic substantive_review
        open_questions: list[str] = []
        substantive = review.get("substantive_review", {})
        if isinstance(substantive, dict):
            for issue in substantive.get("issues", []):
                if isinstance(issue, dict) and issue.get("severity") in ("minor", "major"):
                    desc = issue.get("description", "")
                    if desc:
                        open_questions.append(desc)
        open_questions = open_questions[:5]

        return cls(
            run_id=run_id,
            dataset=ctx.dataset_name,
            task_type=getattr(ctx, "task_type", "prediction"),
            outcome_variable=str(outcome_var),
            predictor_set=predictor_set,
            best_model=best_model,
            best_metric_value=best_metric_value,
            primary_metric=primary_metric,
            verdict=verdict,
            quality_score=quality_score,
            top_features=top_features,
            open_questions=open_questions,
            research_question=research_question,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


@dataclass
class KnowledgeGraph:
    """Cross-run aggregate knowledge derived from all RunEntry records."""

    studied_outcomes: dict[str, list[str]] = field(default_factory=dict)
    strong_predictors: dict[str, float] = field(default_factory=dict)
    open_questions: list[str] = field(default_factory=list)
    last_updated: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "studied_outcomes": self.studied_outcomes,
            "strong_predictors": self.strong_predictors,
            "open_questions": self.open_questions,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnowledgeGraph:
        return cls(
            studied_outcomes=data.get("studied_outcomes", {}),
            strong_predictors=data.get("strong_predictors", {}),
            open_questions=data.get("open_questions", []),
            last_updated=data.get("last_updated", ""),
        )


@dataclass(frozen=True)
class TypedKGEdge:
    """Scientific KG v3 typed relational edge connecting empirical & methodological studies."""

    edge_type: str
    source_id: str
    target_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.edge_type not in VALID_KG_EDGE_TYPES:
            raise ValueError(f"Unsupported KG edge_type {self.edge_type!r}. Valid: {VALID_KG_EDGE_TYPES}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_type": self.edge_type,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "metadata": dict(self.metadata),
            "timestamp": self.timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TypedKGEdge:
        return cls(
            edge_type=str(data.get("edge_type") or ""),
            source_id=str(data.get("source_id") or ""),
            target_id=str(data.get("target_id") or ""),
            metadata=dict(data.get("metadata") or {}),
            timestamp=str(data.get("timestamp") or ""),
        )


@dataclass
class VerifiedStudyNode:
    """V7 M4.2 typed Scientific KG node — admitted ONLY when released AND falsifier-clean."""

    study_id: str
    dataset: str
    track: str
    task_type: str
    estimand: str
    population: str
    primary_estimate: dict[str, Any] = field(default_factory=dict)
    sensitivity: dict[str, Any] = field(default_factory=dict)
    adaptive_probes: list[dict[str, Any]] = field(default_factory=list)
    lsar_median: float | None = None
    unresolved_threats: list[str] = field(default_factory=list)
    phase2_gap_links: list[str] = field(default_factory=list)
    research_question: str = ""
    methodological_metadata: dict[str, Any] = field(default_factory=dict)
    released: bool = True
    falsifier_clean: bool = True
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "study_id": self.study_id,
            "dataset": self.dataset,
            "track": self.track,
            "task_type": self.task_type,
            "estimand": self.estimand,
            "population": self.population,
            "primary_estimate": dict(self.primary_estimate),
            "sensitivity": dict(self.sensitivity),
            "adaptive_probes": [dict(p) for p in self.adaptive_probes],
            "lsar_median": self.lsar_median,
            "unresolved_threats": list(self.unresolved_threats),
            "phase2_gap_links": list(self.phase2_gap_links),
            "research_question": self.research_question,
            "released": bool(self.released),
            "falsifier_clean": bool(self.falsifier_clean),
            "timestamp": self.timestamp,
        }
        if self.methodological_metadata:
            out["methodological_metadata"] = dict(self.methodological_metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifiedStudyNode:
        lsar_raw = data.get("lsar_median")
        lsar_val = float(lsar_raw) if isinstance(lsar_raw, (int, float)) else None
        return cls(
            study_id=str(data.get("study_id") or ""),
            dataset=str(data.get("dataset") or ""),
            track=str(data.get("track") or "empirical"),
            task_type=str(data.get("task_type") or ""),
            estimand=str(data.get("estimand") or ""),
            population=str(data.get("population") or ""),
            primary_estimate=dict(data.get("primary_estimate") or {}),
            sensitivity=dict(data.get("sensitivity") or {}),
            adaptive_probes=[
                dict(p) for p in (data.get("adaptive_probes") or []) if isinstance(p, Mapping)
            ],
            lsar_median=lsar_val,
            unresolved_threats=[str(t) for t in (data.get("unresolved_threats") or []) if str(t).strip()],
            phase2_gap_links=[str(g) for g in (data.get("phase2_gap_links") or []) if str(g).strip()],
            research_question=str(data.get("research_question") or ""),
            methodological_metadata=dict(data.get("methodological_metadata") or {}),
            released=bool(data.get("released", False)),
            falsifier_clean=bool(data.get("falsifier_clean", False)),
            timestamp=str(data.get("timestamp") or ""),
        )


# ---------------------------------------------------------------------------
# Fail-closed Scientific KG Admission Guard & Node Builder
# ---------------------------------------------------------------------------


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def check_verified_study_admission(
    run_status: Mapping[str, Any] | None,
    micro_falsifier_report: Mapping[str, Any] | None,
    *,
    posthoc_falsifier_report: Mapping[str, Any] | None = None,
    require_posthoc_clean: bool = False,
) -> tuple[bool, list[str]]:
    """Fail-closed admission check for ``verified_studies`` Scientific KG nodes.

    A study is admitted ONLY if:
    1. ``run_status.released is True`` and ``terminal_state == "COMPLETED"``
       and ``unverified`` is not True.
    2. ``micro_falsifier_report`` exists and records ``summary.falsifier_clean is True``,
       ``summary.total_unresolved_errors == 0``, and ``summary.any_parse_error is not True``.
    3. If ``posthoc_falsifier_report`` is provided (or ``require_posthoc_clean=True``),
       it must record ``clean is True`` and ``n_errors == 0``.
    """
    reasons: list[str] = []
    if not isinstance(run_status, Mapping):
        reasons.append("missing run_status.json")
    else:
        if run_status.get("released") is not True:
            reasons.append(f"run not released (released={run_status.get('released')!r})")
        term = str(run_status.get("terminal_state") or "").upper()
        if term and term != "COMPLETED":
            reasons.append(f"terminal_state is {term!r}, expected 'COMPLETED'")
        if run_status.get("unverified") is True:
            reasons.append("run marked unverified=True by Critic")

    if not isinstance(micro_falsifier_report, Mapping):
        reasons.append("missing micro_falsifier_report.json")
    else:
        summary = micro_falsifier_report.get("summary")
        if not isinstance(summary, Mapping):
            reasons.append("micro_falsifier_report missing summary block")
        else:
            if summary.get("falsifier_clean") is not True:
                reasons.append(
                    f"micro_falsifier not clean (falsifier_clean={summary.get('falsifier_clean')!r})"
                )
            unres = summary.get("total_unresolved_errors")
            if isinstance(unres, (int, float)) and unres > 0:
                reasons.append(f"micro_falsifier has {int(unres)} unresolved error(s)")
            if summary.get("any_parse_error") is True:
                reasons.append("micro_falsifier recorded a parse error")

    if posthoc_falsifier_report is not None:
        if not isinstance(posthoc_falsifier_report, Mapping) or posthoc_falsifier_report.get("clean") is not True:
            n_err = (
                posthoc_falsifier_report.get("n_errors")
                if isinstance(posthoc_falsifier_report, Mapping)
                else "missing"
            )
            reasons.append(f"post-hoc falsifier not clean (n_errors={n_err!r})")
    elif require_posthoc_clean:
        reasons.append("missing post-hoc falsifier report while require_posthoc_clean=True")

    return len(reasons) == 0, reasons


def _infer_track(task_type: str, research_spec: Mapping[str, Any]) -> str:
    tt = str(task_type or research_spec.get("task_type") or "").strip().lower()
    if tt in ("simulation", "methodological_simulation", "phase2_simulation") or research_spec.get("protocol_sha256"):
        return "phase2_simulation"
    if tt:
        return f"empirical_{tt}"
    return "empirical"


def _extract_primary_estimate(
    task_type: str,
    research_spec: Mapping[str, Any],
    results: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Extract ``(estimand, population, primary_estimate_dict)`` across all tracks."""
    tt = str(task_type or research_spec.get("task_type") or "").strip().lower()
    estimates = results.get("estimates") if isinstance(results.get("estimates"), Mapping) else {}

    # Phase 2 ADEMP simulation track
    if tt in ("simulation", "methodological_simulation", "phase2_simulation") or results.get("simulation_summary"):
        sim_sum = results.get("simulation_summary") if isinstance(results.get("simulation_summary"), Mapping) else {}
        estimand = str(results.get("estimand") or research_spec.get("estimand") or "simulation_estimand")
        pop = str(sim_sum.get("dgp_summary") or research_spec.get("data_generating_mechanism") or "simulation_dgp")
        primary = {
            "method": str(sim_sum.get("primary_method") or results.get("best_method") or ""),
            "metric": str(sim_sum.get("primary_measure") or "coverage_and_bias"),
            "value": sim_sum.get("primary_value"),
            "mcse": sim_sum.get("primary_mcse"),
            "n_replications": sim_sum.get("replications"),
            "protocol_sha256": results.get("protocol_sha256"),
        }
        return estimand, pop[:200], primary

    # Causal SOO / ITR / DiD
    if tt.startswith("causal") and estimates:
        prim_key = str(research_spec.get("primary_method") or ("M7" if tt == "causal_itr" else "M2"))
        # Normalize keys like M2_psm -> M2
        if prim_key not in estimates:
            short = prim_key.split("_")[0]
            prim_key = short if short in estimates else next(iter(estimates.keys()))
        blk = estimates.get(prim_key) if isinstance(estimates.get(prim_key), Mapping) else {}
        estimand = str(blk.get("estimand") or results.get("estimand") or research_spec.get("target_estimand_hint") or "ATT")
        pop = str(blk.get("population") or results.get("population") or "analytic sample")
        val = blk.get("point_estimate")
        if val is None:
            val = blk.get("value_gain_vs_best_constant") if blk.get("value_gain_vs_best_constant") is not None else blk.get("ate")
        primary = {
            "method": prim_key,
            "metric": "value_gain_vs_best_constant" if "value_gain_vs_best_constant" in blk else estimand,
            "value": val,
            "se": blk.get("se"),
            "ci_lower": blk.get("ci_lower") if blk.get("ci_lower") is not None else blk.get("gain_ci_lower"),
            "ci_upper": blk.get("ci_upper") if blk.get("ci_upper") is not None else blk.get("gain_ci_upper"),
        }
        return estimand, pop[:200], primary

    # Psychometrics
    if tt == "psychometrics":
        mr = results.get("measurement_results") if isinstance(results.get("measurement_results"), Mapping) else {}
        cfa = mr.get("P3_cfa") if isinstance(mr.get("P3_cfa"), Mapping) else {}
        fit = cfa.get("fit_robust") if isinstance(cfa.get("fit_robust"), Mapping) else (
            cfa.get("fit") if isinstance(cfa.get("fit"), Mapping) else {}
        )
        estimand = "psychometric_fit_and_invariance"
        pop = str(research_spec.get("target_population") or "analytic sample")
        primary = {
            "method": str(cfa.get("estimator") or "WLSMV"),
            "metric": "cfi_rmsea",
            "cfi": fit.get("cfi"),
            "rmsea": fit.get("rmsea"),
            "srmr": fit.get("srmr"),
            "invariance_highest_level": results.get("invariance_highest_level"),
        }
        return estimand, pop[:200], primary

    # Prediction
    estimand = str(results.get("primary_metric") or "roc_auc")
    pop = str(research_spec.get("target_population") or "held-out test split")
    primary = {
        "method": str(results.get("best_model") or ""),
        "metric": estimand,
        "value": results.get("best_metric_value"),
        "ci_lower": results.get("best_metric_ci_lower"),
        "ci_upper": results.get("best_metric_ci_upper"),
    }
    return estimand, pop[:200], primary


def build_verified_study_node(
    *,
    study_id: str,
    dataset: str,
    task_type: str,
    research_spec: Mapping[str, Any],
    results: Mapping[str, Any],
    review_report: Mapping[str, Any] | None = None,
    adaptive_probes: Mapping[str, Any] | None = None,
    lsar_score: Mapping[str, Any] | None = None,
    phase2_gap_links: Sequence[str] | None = None,
) -> VerifiedStudyNode:
    """Compile a typed ``VerifiedStudyNode`` from verified run artifacts."""
    estimand, population, primary_est = _extract_primary_estimate(task_type, research_spec, results)

    # Compact sensitivity digest
    sens: dict[str, Any] = {}
    raw_sens = results.get("sensitivity") if isinstance(results.get("sensitivity"), Mapping) else {}
    for k in ("e_value_point", "e_value_ci", "rosenbaum_gamma_critical"):
        if raw_sens.get(k) is not None:
            sens[k] = raw_sens[k]
    cal = results.get("calibration") if isinstance(results.get("calibration"), Mapping) else {}
    for k in ("ece", "brier", "calibration_slope"):
        if cal.get(k) is not None:
            sens[k] = cal[k]
    if results.get("invariance_highest_level") is not None:
        sens["invariance_highest_level"] = results["invariance_highest_level"]
    if isinstance(results.get("dif_flagged_items"), list):
        sens["dif_flagged_items"] = list(results["dif_flagged_items"])[:10]

    # Compact adaptive probes summary
    ap_src = adaptive_probes if isinstance(adaptive_probes, Mapping) else results.get("adaptive_probes")
    probes_list: list[dict[str, Any]] = []
    if isinstance(ap_src, Mapping) and isinstance(ap_src.get("probes"), Mapping):
        for pid, pblk in ap_src["probes"].items():
            if not isinstance(pblk, Mapping):
                continue
            probes_list.append(
                {
                    "probe_id": str(pid),
                    "status": str(pblk.get("status") or ""),
                    "interpretation_note": str(pblk.get("interpretation_note") or "")[:200],
                }
            )

    # Unresolved threats from Critic substantive rival explanations
    threats: list[str] = []
    if isinstance(review_report, Mapping):
        sub = review_report.get("substantive_review")
        if isinstance(sub, Mapping) and isinstance(sub.get("rival_explanations"), list):
            threats = [str(x).strip()[:220] for x in sub["rival_explanations"] if str(x).strip()][:5]

    lsar_median: float | None = None
    if isinstance(lsar_score, Mapping) and isinstance(lsar_score.get("overall_median"), (int, float)):
        lsar_median = float(lsar_score["overall_median"])

    links = [str(g).strip() for g in (phase2_gap_links or []) if str(g).strip()]
    if research_spec.get("gap_memo_sha256") and str(research_spec["gap_memo_sha256"]) not in links:
        links.append(str(research_spec["gap_memo_sha256"]))

    return VerifiedStudyNode(
        study_id=study_id,
        dataset=dataset,
        track=_infer_track(task_type, research_spec),
        task_type=str(task_type or research_spec.get("task_type") or ""),
        estimand=estimand,
        population=population,
        primary_estimate=primary_est,
        sensitivity=sens,
        adaptive_probes=probes_list,
        lsar_median=lsar_median,
        unresolved_threats=threats,
        phase2_gap_links=links,
        research_question=str(research_spec.get("research_question") or "")[:300],
        released=True,
        falsifier_clean=True,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# ---------------------------------------------------------------------------
# FindingsMemory
# ---------------------------------------------------------------------------


class FindingsMemory:
    """Persistent cross-run knowledge store (v2 Scientific KG + v1 backward compat)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.schema_version: str = SCHEMA_VERSION
        self.runs: list[RunEntry] = []
        self.knowledge_graph: KnowledgeGraph = KnowledgeGraph()
        self.verified_studies: list[VerifiedStudyNode] = []
        self.relational_edges: list[TypedKGEdge] = []

    # ------------------------------------------------------------------
    # Class methods
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str) -> FindingsMemory:
        """Load v1 or v2 YAML file; return empty instance if file missing or corrupt."""
        instance = cls(path)
        if not os.path.exists(path):
            return instance
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if not isinstance(data, dict):
                return instance
            for run_data in data.get("runs", []) or []:
                try:
                    if isinstance(run_data, dict):
                        instance.runs.append(RunEntry.from_dict(run_data))
                except Exception:
                    pass
            kg_data = data.get("knowledge_graph", {})
            if isinstance(kg_data, dict) and kg_data:
                instance.knowledge_graph = KnowledgeGraph.from_dict(kg_data)
            for vs_data in data.get("verified_studies", []) or []:
                try:
                    if isinstance(vs_data, Mapping):
                        node = VerifiedStudyNode.from_dict(vs_data)
                        # Enforce admission invariant on load too (never load corrupted unverified nodes)
                        if node.study_id and node.released and node.falsifier_clean:
                            instance.verified_studies.append(node)
                except Exception:
                    pass
            for edge_data in data.get("relational_edges", []) or []:
                try:
                    if isinstance(edge_data, Mapping):
                        instance.relational_edges.append(TypedKGEdge.from_dict(edge_data))
                except Exception:
                    pass
        except Exception:
            pass
        return instance

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_run(self, entry: RunEntry) -> None:
        """Append a new run and refresh the legacy aggregate knowledge graph.

        Fail-closed production hygiene: refuses unit-test fixture dummy run_ids
        (`test_*` / `tmp*`) when targeting production `findings_memory/memory.yaml`.
        """
        if _is_production_memory_path(self.path) and is_unit_test_dummy_run_id(entry.run_id):
            return
        self.runs.append(entry)
        self._update_knowledge_graph(entry)

    def add_relational_edge(self, edge: TypedKGEdge) -> None:
        """Append or update a typed KG v3 relational edge."""
        key = (edge.edge_type, edge.source_id, edge.target_id)
        self.relational_edges = [
            e for e in self.relational_edges if (e.edge_type, e.source_id, e.target_id) != key
        ]
        self.relational_edges.append(edge)

    def add_verified_study(
        self,
        node: VerifiedStudyNode,
        *,
        released: bool,
        falsifier_clean: bool,
    ) -> bool:
        """Admit *node* to ``verified_studies`` ONLY when BOTH *released* and *falsifier_clean* are True."""
        if not (released is True and falsifier_clean is True):
            return False
        if not (node.released is True and node.falsifier_clean is True):
            return False
        if not str(node.study_id).strip():
            return False
        deduped = [s for s in self.verified_studies if s.study_id != node.study_id]
        deduped.append(node)
        self.verified_studies = deduped
        return True

    def _update_knowledge_graph(self, entry: RunEntry) -> None:
        """Update aggregate knowledge from the new entry."""
        kg = self.knowledge_graph
        if entry.outcome_variable:
            kg.studied_outcomes.setdefault(entry.outcome_variable, [])
            if entry.run_id not in kg.studied_outcomes[entry.outcome_variable]:
                kg.studied_outcomes[entry.outcome_variable].append(entry.run_id)
        for feat in entry.top_features:
            kg.strong_predictors[feat] = kg.strong_predictors.get(feat, 0) + 1
        for q in entry.open_questions:
            if q and q not in kg.open_questions:
                kg.open_questions.append(q)
        kg.open_questions = kg.open_questions[-20:]
        kg.last_updated = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Atomically write v2 memory to YAML (PID+thread tmp rename prevents corruption)."""
        parent = os.path.dirname(self.path) if os.path.dirname(self.path) else "."
        os.makedirs(parent, exist_ok=True)
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "runs": [r.to_dict() for r in self.runs],
            "knowledge_graph": self.knowledge_graph.to_dict(),
            "verified_studies": [s.to_dict() for s in self.verified_studies],
            "relational_edges": [e.to_dict() for e in self.relational_edges],
        }
        tmp_path = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            os.replace(tmp_path, self.path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def record_run_atomic(
        cls,
        path: str,
        entry: RunEntry,
        *,
        verified_study: VerifiedStudyNode | None = None,
        released: bool = False,
        falsifier_clean: bool = False,
    ) -> FindingsMemory:
        """Reload *path* under an exclusive flock, deduplicate by ``run_id``, rebuild KG, preserve ``verified_studies``, and save."""
        parent = os.path.dirname(path) if os.path.dirname(path) else "."
        os.makedirs(parent, exist_ok=True)
        lock_path = path + ".lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                loaded = cls.load(path)
                deduped: list[RunEntry] = []
                replaced = False
                for existing in loaded.runs:
                    if existing.run_id and existing.run_id == entry.run_id:
                        if not replaced:
                            deduped.append(entry)
                            replaced = True
                    else:
                        deduped.append(existing)
                if not replaced:
                    deduped.append(entry)
                fresh = cls(path)
                for item in deduped:
                    fresh.add_run(item)
                # Preserve all existing verified_studies across run updates
                fresh.verified_studies = list(loaded.verified_studies)
                if verified_study is not None:
                    fresh.add_verified_study(
                        verified_study,
                        released=released,
                        falsifier_clean=falsifier_clean,
                    )
                fresh.save()
                return fresh
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @classmethod
    def admit_from_run_dir_atomic(
        cls,
        path: str,
        run_dir: str | os.PathLike[str],
        *,
        phase2_gap_links: Sequence[str] | None = None,
        require_posthoc_clean: bool = False,
        posthoc_filename: str | None = None,
    ) -> tuple[bool, list[str], FindingsMemory]:
        """Inspect a completed run directory and admit to ``verified_studies`` ONLY if fail-closed checks pass."""
        rdir = Path(run_dir)
        run_status = _read_json_safe(rdir / "run_status.json")
        mf_report = _read_json_safe(rdir / "micro_falsifier_report.json")
        posthoc_report: dict[str, Any] | None = None
        if posthoc_filename:
            posthoc_report = _read_json_safe(rdir / posthoc_filename)
        elif (rdir / "v7_posthoc_falsifier.json").is_file():
            posthoc_report = _read_json_safe(rdir / "v7_posthoc_falsifier.json")

        admitted, reasons = check_verified_study_admission(
            run_status,
            mf_report,
            posthoc_falsifier_report=posthoc_report,
            require_posthoc_clean=require_posthoc_clean,
        )
        if not admitted:
            return False, reasons, cls.load(path)

        spec = _read_json_safe(rdir / "research_spec.json") or {}
        results = _read_json_safe(rdir / "results.json") or {}
        review = _read_json_safe(rdir / "review_report.json")
        probes = _read_json_safe(rdir / "adaptive_probes.json")
        lsar = _read_json_safe(rdir / "v7_lsar_score.json")
        dataset = str(
            (run_status or {}).get("dataset_name")
            or spec.get("dataset")
            or ""
        )
        task_type = str(
            (run_status or {}).get("task_type")
            or spec.get("task_type")
            or ""
        )
        node = build_verified_study_node(
            study_id=rdir.name,
            dataset=dataset,
            task_type=task_type,
            research_spec=spec,
            results=results,
            review_report=review,
            adaptive_probes=probes,
            lsar_score=lsar,
            phase2_gap_links=phase2_gap_links,
        )

        parent = os.path.dirname(path) if os.path.dirname(path) else "."
        os.makedirs(parent, exist_ok=True)
        lock_path = path + ".lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                loaded = cls.load(path)
                ok = loaded.add_verified_study(node, released=True, falsifier_clean=True)
                if ok:
                    loaded.save()
                return ok, ([] if ok else ["failed node validation"]), loaded
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @classmethod
    def attach_lsar_score_atomic(
        cls,
        path: str,
        study_id: str,
        lsar_median: float,
    ) -> bool:
        """Update ``lsar_median`` on an already-admitted ``verified_studies`` node."""
        if not os.path.exists(path):
            return False
        lock_path = path + ".lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                loaded = cls.load(path)
                updated = False
                for node in loaded.verified_studies:
                    if node.study_id == study_id:
                        node.lsar_median = round(float(lsar_median), 4)
                        updated = True
                        break
                if updated:
                    loaded.save()
                return updated
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _matching_runs(self, dataset_name: str | None) -> list[RunEntry]:
        if dataset_name is None:
            return list(self.runs)
        target = str(dataset_name).strip()
        if not target:
            return []
        matched: list[RunEntry] = []
        for entry in self.runs:
            if entry.dataset:
                if entry.dataset == target:
                    matched.append(entry)
            elif target in entry.run_id:
                matched.append(entry)
        return matched

    def get_verified_studies(
        self,
        *,
        dataset_name: str | None = None,
        track: str | None = None,
    ) -> list[VerifiedStudyNode]:
        """Query admitted ``verified_studies`` nodes by dataset and/or track."""
        nodes = list(self.verified_studies)
        if dataset_name is not None:
            target = str(dataset_name).strip()
            nodes = [n for n in nodes if n.dataset == target]
        if track is not None:
            t_norm = str(track).strip().lower()
            nodes = [n for n in nodes if n.track.lower() == t_norm]
        return nodes

    def get_studied_outcomes(self, dataset_name: str | None = None) -> list[str]:
        """Return list of outcome variables studied in prior runs."""
        if dataset_name is None:
            return list(self.knowledge_graph.studied_outcomes.keys())
        return list(
            dict.fromkeys(
                entry.outcome_variable
                for entry in self._matching_runs(dataset_name)
                if entry.outcome_variable
            )
        )

    def get_open_questions(self) -> list[str]:
        """Return curated list of open questions from prior runs."""
        return list(self.knowledge_graph.open_questions)

    def get_methodological_studies(self) -> list[VerifiedStudyNode]:
        """Return all verified methodological / Phase 2 simulation nodes in Scientific KG v2."""
        return [
            n
            for n in self.verified_studies
            if n.track.lower() in ("methodology", "phase2_simulation", "simulation")
            or bool(n.methodological_metadata)
        ]

    def format_methodological_memory_for_discovery(self) -> str:
        """Render prior verified methodological studies for gap discovery deduplication & extensions."""
        mnodes = self.get_methodological_studies()
        if not mnodes:
            return ""
        lines = [
            "## PRIOR VERIFIED QMARS METHODOLOGICAL STUDIES IN SCIENTIFIC KG V2 (DO NOT DUPLICATE; PROPOSE GENUINE EXTENSIONS)"
        ]
        for node in mnodes[-12:]:
            mm = node.methodological_metadata or {}
            arms = ", ".join(str(a) for a in (mm.get("competing_arms") or [])[:6])
            ds = mm.get("dataset_illustrated") or node.dataset
            win = mm.get("winning_regime") or "regime-dependent"
            non_win = mm.get("non_win_regime") or "baseline validity tie"
            sha = str(mm.get("protocol_sha256") or "")[:16]
            lines.append(
                f"- **{node.study_id}** (`gap_type={mm.get('gap_type', node.task_type)}`, `dataset={ds}`, `sha256={sha}`): "
                f"Estimand: {node.estimand} | Arms: [{arms}] | Winning regime: {win} | Non-win boundary: {non_win}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Summary for LLM injection
    # ------------------------------------------------------------------

    def _format_verified_studies_block(self, dataset_name: str | None = None) -> list[str]:
        vnodes = self.get_verified_studies(dataset_name=dataset_name)
        if not vnodes:
            return []
        out = ["", "**Verified studies in Scientific KG (released + falsifier-clean):**"]
        for node in vnodes[-5:]:
            pe = node.primary_estimate or {}
            pe_str = (
                f"{pe.get('method', '?')} {pe.get('metric', '?')}={pe.get('value')}"
                if pe.get("value") is not None
                else f"{pe.get('method', '?')}"
            )
            lsar_str = f", LSAR={node.lsar_median:.2f}" if node.lsar_median is not None else ""
            out.append(
                f"  - [{node.study_id}] ({node.track}, {node.estimand}): {pe_str}{lsar_str}"
            )
            if node.unresolved_threats:
                out.append(f"    Threats: {node.unresolved_threats[0][:140]}")
        return out

    def to_summary_str(self, dataset_name: str | None = None) -> str:
        """Return a compact human-readable summary for LLM prompt injection."""
        if dataset_name is not None:
            runs = self._matching_runs(dataset_name)
            vnodes = self.get_verified_studies(dataset_name=dataset_name)
            if not runs and not vnodes:
                return ""
            studied: dict[str, list[str]] = {}
            pred_counts: dict[str, int] = {}
            open_qs: list[str] = []
            for entry in runs:
                if entry.outcome_variable:
                    bucket = studied.setdefault(entry.outcome_variable, [])
                    if entry.run_id not in bucket:
                        bucket.append(entry.run_id)
                for feat in entry.top_features:
                    pred_counts[feat] = pred_counts.get(feat, 0) + 1
                for q in entry.open_questions:
                    if q and q not in open_qs:
                        open_qs.append(q)
            lines: list[str] = [f"Prior runs recorded: {len(runs)}", ""]
            if studied:
                lines.append("**Outcomes already studied:**")
                for outcome, run_ids in studied.items():
                    lines.append(f"  - {outcome} (studied in {len(run_ids)} run(s))")
                lines.append("")
            strong_scoped = sorted(pred_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            if strong_scoped:
                lines.append("**Frequently important predictors:**")
                for feat, count in strong_scoped:
                    lines.append(f"  - {feat} (appeared in {int(count)} run(s))")
                lines.append("")
            if runs:
                lines.append("**Recent run summaries:**")
                for entry in runs[-3:]:
                    verdict_str = f"{entry.verdict}"
                    if entry.quality_score is not None:
                        verdict_str += f" (score={entry.quality_score})"
                    metric_str = (
                        f"{entry.primary_metric}={entry.best_metric_value:.3f}"
                        if entry.best_metric_value
                        else ""
                    )
                    lines.append(
                        f"  - [{entry.run_id}] outcome={entry.outcome_variable}, "
                        f"best_model={entry.best_model}, {metric_str}, verdict={verdict_str}"
                    )
                    if entry.research_question:
                        lines.append(f"    RQ: {entry.research_question[:120]}")
                lines.append("")
            questions_scoped = open_qs[-5:]
            if questions_scoped:
                lines.append("**Open questions from prior runs:**")
                for q in questions_scoped:
                    lines.append(f"  - {q[:150]}")
            lines.extend(self._format_verified_studies_block(dataset_name=dataset_name))
            return "\n".join(lines)

        if not self.runs and not self.verified_studies:
            return ""

        lines = [f"Prior runs recorded: {len(self.runs)}", ""]
        studied = self.knowledge_graph.studied_outcomes
        if studied:
            lines.append("**Outcomes already studied:**")
            for outcome, run_ids in studied.items():
                lines.append(f"  - {outcome} (studied in {len(run_ids)} run(s))")
            lines.append("")

        strong = sorted(
            self.knowledge_graph.strong_predictors.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:10]
        if strong:
            lines.append("**Frequently important predictors:**")
            for feat, count in strong:
                lines.append(f"  - {feat} (appeared in {int(count)} run(s))")
            lines.append("")

        if self.runs:
            lines.append("**Recent run summaries:**")
            for entry in self.runs[-3:]:
                verdict_str = f"{entry.verdict}"
                if entry.quality_score is not None:
                    verdict_str += f" (score={entry.quality_score})"
                metric_str = (
                    f"{entry.primary_metric}={entry.best_metric_value:.3f}"
                    if entry.best_metric_value
                    else ""
                )
                lines.append(
                    f"  - [{entry.run_id}] outcome={entry.outcome_variable}, "
                    f"best_model={entry.best_model}, {metric_str}, verdict={verdict_str}"
                )
                if entry.research_question:
                    lines.append(f"    RQ: {entry.research_question[:120]}")
            lines.append("")

        questions = self.knowledge_graph.open_questions[-5:]
        if questions:
            lines.append("**Open questions from prior runs:**")
            for q in questions:
                lines.append(f"  - {q[:150]}")

        lines.extend(self._format_verified_studies_block(dataset_name=None))
        return "\n".join(lines)

    @classmethod
    def admit_methodological_finding(
        cls,
        path: str | os.PathLike[str],
        candidate_dir: str | os.PathLike[str],
        *,
        study_id: str | None = None,
        falsifier_errors_override: int | None = None,
        require_confirmatory_replications: bool = False,
    ) -> tuple[bool, list[str], FindingsMemory]:
        """Fail-closed Scientific KG v2 admission for QMARS methodological studies.

        Requires ALL THREE invariants:
          1. `released == True` in `run_status.json`
          2. `verify_frozen == True` (canonical SHA-256 of `frozen_protocol.json` matches
             both its recorded `protocol_sha256` AND `results.json['protocol_sha256']`)
          3. `falsifier_errors == 0` across post-hoc / Step (d3) falsifier audit reports.
        """
        return admit_methodological_finding(
            path,
            candidate_dir,
            study_id=study_id,
            falsifier_errors_override=falsifier_errors_override,
            require_confirmatory_replications=require_confirmatory_replications,
        )


def admit_methodological_finding(
    memory_path: str | os.PathLike[str],
    candidate_dir: str | os.PathLike[str],
    *,
    study_id: str | None = None,
    falsifier_errors_override: int | None = None,
    require_confirmatory_replications: bool = False,
) -> tuple[bool, list[str], FindingsMemory]:
    """Fail-closed Scientific KG v2 admission for QMARS methodological studies."""
    from src.research.protocol import protocol_from_dict, verify_frozen

    mem_p = str(memory_path)
    cdir = Path(candidate_dir)
    reasons: list[str] = []

    run_status = _read_json_safe(cdir / "run_status.json")
    if not isinstance(run_status, Mapping) or run_status.get("released") is not True:
        reasons.append(
            f"Study not released (released={run_status.get('released') if isinstance(run_status, Mapping) else None!r})."
        )

    frozen_rec = _read_json_safe(cdir / "frozen_protocol.json")
    results_obj = _read_json_safe(cdir / "results.json") or {}
    spec_obj = _read_json_safe(cdir / "research_spec.json") or {}
    proto_sha = ""
    proto = None

    if not isinstance(frozen_rec, Mapping) or not frozen_rec.get("protocol"):
        reasons.append("Missing frozen_protocol.json.")
    else:
        proto_sha = str(frozen_rec.get("protocol_sha256") or "").strip()
        try:
            proto = protocol_from_dict(frozen_rec["protocol"])
            if not proto_sha or not verify_frozen(proto, proto_sha):
                reasons.append("verify_frozen FAILED on frozen_protocol.json (SHA-256 mismatch).")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"Invalid frozen_protocol.json: {exc}")

        res_sha = str(results_obj.get("protocol_sha256") or "").strip()
        if proto_sha and res_sha != proto_sha:
            reasons.append(
                f"results.json protocol_sha256 ({res_sha[:12]}) != frozen_protocol ({proto_sha[:12]})."
            )
        if proto is not None and (require_confirmatory_replications or (cdir / "paper.pdf").is_file()):
            r_exec = int(results_obj.get("replications_executed") or 0)
            r_targ = int(proto.replications)
            if r_exec < r_targ:
                reasons.append(
                    f"Underpowered exploratory run: executed replications ({r_exec}) < frozen confirmatory target ({r_targ})."
                )

    # Check falsifier_errors == 0
    if falsifier_errors_override is not None:
        if int(falsifier_errors_override) != 0:
            reasons.append(f"falsifier_errors={falsifier_errors_override} (must be 0).")
    else:
        checked_any_falsifier = False
        pdf_p = cdir / "paper.pdf"
        sonnet_txt_p = cdir / "v7_posthoc_falsifier_sonnet_text.json"
        has_sonnet_txt_fb = sonnet_txt_p.is_file()
        for fname in (
            "v7_posthoc_falsifier_anthropic.json",
            "v7_posthoc_falsifier_sonnet_text.json",
            "v7_posthoc_falsifier_deepseek.json",
            "v7_posthoc_falsifier.json",
        ):
            fpath = cdir / fname
            if (
                fname == "v7_posthoc_falsifier_deepseek.json"
                and has_sonnet_txt_fb
                and fpath.is_file()
                and pdf_p.is_file()
                and fpath.stat().st_mtime < pdf_p.stat().st_mtime - 5.0
            ):
                # Superseded pre-repair DeepSeek report when DeepSeek balance exhausted and Sonnet text-mode fallback ran
                continue
            rep = _read_json_safe(fpath)
            if isinstance(rep, Mapping):
                checked_any_falsifier = True
                n_err = int(rep.get("n_errors") if rep.get("n_errors") is not None else -1)
                if not rep.get("clean") or n_err != 0:
                    reasons.append(f"{fname} not clean (n_errors={n_err}).")
        if not checked_any_falsifier:
            d3_rep = _read_json_safe(cdir / "pdf_falsifier_repair.json")
            if isinstance(d3_rep, Mapping) and d3_rep.get("ran"):
                checked_any_falsifier = True
                d3_err = d3_rep.get("final_errors_observed")
                if d3_err is None or int(d3_err) != 0:
                    reasons.append(f"pdf_falsifier_repair.json final_errors_observed={d3_err!r} (must be 0).")
        if not checked_any_falsifier:
            reasons.append("No post-hoc or Step (d3) PDF falsifier report found confirming 0 errors.")

    if reasons:
        return False, reasons, FindingsMemory.load(mem_p)

    sid = str(study_id or cdir.name).strip()
    gap_type = str((proto.gap_type if proto else None) or spec_obj.get("gap_type") or "neutral_comparison")
    estimand = str(results_obj.get("estimand") or (proto.estimands if proto else "") or spec_obj.get("estimand") or "")
    arms = list(results_obj.get("methods") or ((proto.extra or {}).get("arms") if proto else ()) or ())
    dgp_labels = results_obj.get("dgp_labels") if isinstance(results_obj.get("dgp_labels"), Mapping) else {}
    dgp_factors = list(dgp_labels.keys()) or list(((proto.extra or {}).get("dgp_cells") if proto else ()) or ())

    emp = results_obj.get("empirical_illustration") if isinstance(results_obj.get("empirical_illustration"), Mapping) else {}
    ds_illustrated = str(
        emp.get("dataset_id")
        or ((proto.extra or {}).get("recommended_dataset") if proto else "")
        or spec_obj.get("dataset")
        or "synthetic_ademp_simulation"
    )

    # Summarize winning & non-win regimes from pairwise_comparisons with V9 nominal coverage adequacy filter!
    sim_cells_map = results_obj.get("simulation_cells") if isinstance(results_obj.get("simulation_cells"), Mapping) else {}
    pw = results_obj.get("pairwise_comparisons") if isinstance(results_obj.get("pairwise_comparisons"), list) else []
    wins: list[str] = []
    excluded_undercovering_winners: list[str] = []
    for c in pw:
        if not (isinstance(c, Mapping) and c.get("metric") == "rmse" and c.get("exceeds_2mcse") is True):
            continue
        d_id = str(c.get("dgp_id") or "")
        w_arm = str(c.get("winner") or "")
        cell_rec = ((sim_cells_map.get(d_id) or {}).get(w_arm)) if isinstance(sim_cells_map.get(d_id), Mapping) else None
        cov_val = cell_rec.get("coverage") if isinstance(cell_rec, Mapping) else None
        if isinstance(cov_val, (int, float)) and float(cov_val) < 0.90:
            excluded_undercovering_winners.append(f"{d_id}:{w_arm}(cov={float(cov_val):.3f})")
            continue
        wins.append(f"{d_id}:{w_arm}")

    ties = [
        f"{c.get('dgp_id')}:{c.get('method_a')}~{c.get('method_b')}"
        for c in pw
        if isinstance(c, Mapping) and c.get("metric") == "rmse" and c.get("exceeds_2mcse") is False
    ]
    winning_regime = "; ".join(wins[:5]) if wins else "conditional separation across coverage-adequate stress cells"
    non_win_regime = (
        "; ".join(ties[:5])
        if ties
        else "; ".join(str(s) for s in (spec_obj.get("confounding_or_bias_scenarios") or ())[:3])
    )

    gate_rep = _read_json_safe(cdir / "v8_methods_review_gate.json")
    gate_med = (
        float(gate_rep["overall_median"])
        if isinstance(gate_rep, Mapping) and isinstance(gate_rep.get("overall_median"), (int, float))
        else None
    )

    sim_sum = results_obj.get("simulation_summary") if isinstance(results_obj.get("simulation_summary"), Mapping) else {}
    meth_meta: dict[str, Any] = {
        "study_id": sid,
        "title": str((proto.title if proto else None) or spec_obj.get("title") or sid),
        "gap_type": gap_type,
        "estimand": estimand,
        "competing_arms": arms,
        "dgp_factors": dgp_factors,
        "winning_regime": winning_regime,
        "non_win_regime": non_win_regime,
        "excluded_undercovering_winners": sorted(set(excluded_undercovering_winners)),
        "dataset_illustrated": ds_illustrated,
        "protocol_sha256": proto_sha,
        "gap_memo_sha256": str(results_obj.get("gap_memo_sha256") or (proto.gap_memo_sha256 if proto else "")),
        "methods_gate_median": gate_med,
    }

    node = VerifiedStudyNode(
        study_id=sid,
        dataset=ds_illustrated,
        track="methodology",
        task_type=gap_type,
        estimand=estimand[:240],
        population=", ".join(str(x) for x in dgp_factors[:6])[:200] or "ADEMP factorial grid",
        primary_estimate={
            "method": str(sim_sum.get("primary_method") or (arms[0] if arms else "")),
            "metric": str(sim_sum.get("primary_measure") or "rmse"),
            "value": sim_sum.get("primary_value"),
            "mcse": sim_sum.get("primary_mcse"),
            "n_replications": results_obj.get("replications_executed"),
            "protocol_sha256": proto_sha,
        },
        lsar_median=gate_med,
        phase2_gap_links=[meth_meta["gap_memo_sha256"]] if meth_meta["gap_memo_sha256"] else [],
        research_question=str((proto.aims if proto else None) or spec_obj.get("research_question") or "")[:300],
        methodological_metadata=meth_meta,
        released=True,
        falsifier_clean=True,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    parent = os.path.dirname(mem_p) if os.path.dirname(mem_p) else "."
    os.makedirs(parent, exist_ok=True)
    lock_path = mem_p + ".lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            loaded = FindingsMemory.load(mem_p)
            ok = loaded.add_verified_study(node, released=True, falsifier_clean=True)
            if ok:
                for arm_name in arms:
                    loaded.add_relational_edge(
                        TypedKGEdge(
                            edge_type="BENCHMARKS_ESTIMATOR",
                            source_id=sid,
                            target_id=str(arm_name),
                            metadata={
                                "gap_type": gap_type,
                                "winning_regime": winning_regime,
                                "non_win_regime": non_win_regime,
                                "protocol_sha256": proto_sha,
                            },
                        )
                    )
                loaded.save()
            return ok, ([] if ok else ["Failed VerifiedStudyNode validation."]), loaded
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def sanitize_findings_memory(
    memory_path: str | os.PathLike[str],
    *,
    backup_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Backup *memory_path* and purge legacy unit-test dummy pollution (`test_*`, `tmp*`)
    while preserving 100% of real historical runs and `verified_studies` nodes.
    """
    mem_p = Path(memory_path)
    if not mem_p.is_file():
        return {"sanitized": False, "reason": f"Missing {mem_p}", "purged_run_ids": []}

    bak_p = Path(backup_path) if backup_path is not None else mem_p.with_name("memory_v8_backup_20261217.yaml")
    if not bak_p.is_file():
        shutil.copy2(mem_p, bak_p)

    loaded = FindingsMemory.load(str(mem_p))
    purged_ids: list[str] = []
    kept_runs: list[RunEntry] = []
    for r in loaded.runs:
        if is_unit_test_dummy_run_id(r.run_id):
            purged_ids.append(r.run_id)
        else:
            kept_runs.append(r)
    loaded.runs = kept_runs

    clean_outcomes: dict[str, list[str]] = {}
    for out_var, run_list in (loaded.knowledge_graph.studied_outcomes or {}).items():
        filtered = [rid for rid in run_list if not is_unit_test_dummy_run_id(str(rid))]
        for rid in run_list:
            if is_unit_test_dummy_run_id(str(rid)) and str(rid) not in purged_ids:
                purged_ids.append(str(rid))
        if filtered:
            clean_outcomes[out_var] = filtered
    loaded.knowledge_graph.studied_outcomes = clean_outcomes
    loaded.knowledge_graph.last_updated = datetime.now(timezone.utc).isoformat()
    loaded.save()
    return {
        "sanitized": True,
        "backup_path": str(bak_p),
        "purged_count": len(purged_ids),
        "purged_run_ids": sorted(set(purged_ids)),
        "remaining_runs_count": len(loaded.runs),
        "verified_studies_preserved": len(loaded.verified_studies),
    }
