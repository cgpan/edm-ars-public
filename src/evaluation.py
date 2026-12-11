"""Paired before/after measurement on deterministic metrics.

The brief (section 7, Evaluation) is precise about how an improvement may be
claimed:

* paired before/after comparisons on locked research specs, with a held-out
  subset that is never tuned on;
* primary metrics are deterministic: release-blocking findings, numeric
  mismatches, unverifiable citations, compile failures, design-conformance
  failures;
* each spec regenerated 2-3 times, so run-to-run variance is measured rather
  than assumed;
* LSAR-Sonnet is secondary and reported pre-gate and post-gate separately.

This module is the deterministic half. It reads finished run directories,
derives the five metrics from artifacts already on disk, and computes a paired
difference per spec with a bootstrap interval over specs -- never over
regenerations, because regenerations of one spec are not independent samples of
the population of research questions.

Two rules are enforced in code rather than in prose:

* a spec marked held_out may not appear in an arm labelled tune;
* a metric that was not measured is reported as None, and a comparison with
  missing values reports how many pairs it dropped. A mean over the runs that
  happened to produce a file is not the mean over the runs.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

#: The five deterministic metrics, in report order.
METRICS: tuple[str, ...] = (
    "blocking_findings",
    "numeric_mismatches",
    "unverifiable_citations",
    "compile_failed",
    "design_conformance_failures",
    # Pipeline-level outcomes, measured even when a run aborted. Without
    # these an arm whose runs never produced a manuscript reads as
    # "not comparable" against an arm that did, which is the wrong answer to
    # the question a paired study asks.
    "completed",
    "paper_produced",
    "released",
)

#: Invariant codes that count as a numeric mismatch even though they are
#: separate checks: a numeral the artifacts cannot produce, in prose or table.
_NUMERIC_CODES = frozenset(
    {"INV_TABLE_NUMERALS_UNRECONCILED", "INV_PROSE_NUMERAL_UNBOUND",
     "INV_NUMERAL_BINDING_SKIPPED"}
)

#: Codes that mean the deliverable does not exist or does not compile.
_COMPILE_CODES = frozenset(
    {"INV_LATEX_NO_PDF", "INV_LATEX_COMPILE_ERROR", "INV_MANUSCRIPT_EMPTY"}
)


class EvaluationError(ValueError):
    """A spec set or an arm is malformed."""


@dataclass(frozen=True)
class ResearchSpec:
    """One locked research spec."""

    spec_id: str
    path: str
    held_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"spec_id": self.spec_id, "path": self.path, "held_out": self.held_out}


@dataclass
class RunMetrics:
    """The five metrics for one finished run, plus what could not be read."""

    run_dir: str
    spec_id: str = ""
    arm: str = ""
    values: dict[str, Optional[float]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": self.run_dir,
            "spec_id": self.spec_id,
            "arm": self.arm,
            "values": self.values,
            "missing": self.missing,
        }


def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _findings(run_dir: Path) -> Optional[list[dict]]:
    """The run's findings, or None when they cannot be read.

    None is not []. A corrupt invariants.json that read as "zero findings"
    would make an unreadable run look like a clean one -- the same failure the
    release decision was fixed for.
    """
    path = run_dir / "invariants.json"
    if not path.exists():
        return None
    payload = _read_json(path)
    if payload is None:
        return None
    findings = payload.get("findings")
    if isinstance(findings, list):
        return [f for f in findings if isinstance(f, dict)]
    return []


def compute_run_metrics(run_dir: Path | str, *, arm: str = "", spec_id: str = "") -> RunMetrics:
    """Derive the deterministic metrics from a finished run's own artifacts.

    Every value comes from a file the run wrote. Nothing is re-computed from
    the manuscript here, so this is a reader, not a second opinion -- the
    opinion is the invariant battery's, which is the point of using its output.
    """
    root = Path(run_dir)
    metrics = RunMetrics(run_dir=str(root), spec_id=spec_id or root.name, arm=arm)
     # Pipeline-level outcomes are measured even when the run aborted: an arm
    # whose runs never produce a manuscript must not read as 'not comparable'.
    # These come from files, not from the invariant battery.
    checkpoint = _read_json(root / "checkpoint.json") or {}
    state = str(checkpoint.get("current_state") or "")
    metrics.values["completed"] = 1.0 if state == "COMPLETED" else 0.0
    metrics.values["paper_produced"] = 1.0 if (root / "paper.pdf").exists() else 0.0
    published = _read_json(root / "run_status.json") or {}
    metrics.values["released"] = 1.0 if published.get("released") is True else 0.0

    findings = _findings(root)

    if findings is not None:
        blocking = sum(
            1 for f in findings if str(f.get("severity", "")).lower() == "critical"
        )
        metrics.values["blocking_findings"] = float(blocking)
        metrics.values["numeric_mismatches"] = float(
            sum(1 for f in findings if f.get("code") in _NUMERIC_CODES)
        )
        metrics.values["compile_failed"] = float(
            1 if any(f.get("code") in _COMPILE_CODES for f in findings) else 0
        )
        metrics.values["design_conformance_failures"] = float(
            sum(1 for f in findings if str(f.get("code", "")).startswith("DESIGN_"))
        )
    else:
        for name in ("blocking_findings", "numeric_mismatches", "compile_failed",
                     "design_conformance_failures"):
            metrics.values[name] = None
            metrics.missing.append(name)

    verification = _read_json(root / "references_verification.json")
    if verification is None:
        metrics.values["unverifiable_citations"] = None
        metrics.missing.append("unverifiable_citations")
    else:
        counts = verification.get("counts") or {}
        metrics.values["unverifiable_citations"] = float(counts.get("not_found", 0))

    return metrics


def load_specs(path: Path | str) -> list[ResearchSpec]:
    """Read a locked spec list: [{spec_id, path, held_out}], or a directory."""
    root = Path(path)
    if root.is_dir():
        specs = [
            ResearchSpec(spec_id=p.stem, path=str(p), held_out=False)
            for p in sorted(root.glob("*.json"))
        ]
        if not specs:
            raise EvaluationError(f"no *.json specs in {root}")
        return specs
    data = json.loads(root.read_text(encoding="utf-8"))
    entries = data.get("specs") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise EvaluationError(f"{root}: expected a non-empty list of specs")
    specs: list[ResearchSpec] = []
    for entry in entries:
        if not isinstance(entry, dict) or "spec_id" not in entry:
            raise EvaluationError(f"{root}: each spec needs spec_id")
        specs.append(
            ResearchSpec(
                spec_id=str(entry["spec_id"]),
                path=str(entry.get("path") or entry["spec_id"]),
                held_out=bool(entry.get("held_out", False)),
            )
        )
    return specs


def check_arm(specs: Iterable[ResearchSpec], arm: str) -> None:
    """Refuse a tuning arm that contains a held-out spec.

    The held-out set exists so a result cannot be produced by tuning on it. A
    label of "tune" is the only enforcement this project has, which is exactly
    why it is checked in code.
    """
    if arm != "tune":
        return
    leaked = [s.spec_id for s in specs if s.held_out]
    if leaked:
        raise EvaluationError(
            "arm 'tune' contains held-out spec(s): " + ", ".join(sorted(leaked))
        )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def paired_difference(
    before: dict[str, list[float]],
    after: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Per-spec means, the paired difference, and a bootstrap interval.

    Keys are spec ids; each value is the per-spec list of regeneration values.
    The bootstrap resamples SPECS, not regenerations.
    """
    shared = sorted(set(before) & set(after))
    if not shared:
        return {"n_pairs": 0, "detail": "no spec appears in both arms"}

    diffs = []
    per_spec = {}
    for spec in shared:
        b = _mean(before[spec])
        a = _mean(after[spec])
        diffs.append(a - b)
        per_spec[spec] = {"before": b, "after": a, "difference": a - b}

    point = _mean(diffs)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(_mean(sample))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[max(0, int(0.975 * len(boots)) - 1)]

    return {
        "n_pairs": len(shared),
        "mean_difference": point,
        "ci_lower": lo,
        "ci_upper": hi,
        "sd_of_differences": _sd(diffs),
        "crosses_zero": lo <= 0.0 <= hi,
        "per_spec": per_spec,
    }


def compare_arms(
    before: dict[str, RunMetrics],
    after: dict[str, RunMetrics],
    *,
    metrics: Iterable[str] = METRICS,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two arms per metric, dropping unmeasured values transparently.

    A metric whose value is None for some run is compared only on the specs
    where BOTH arms measured it, and the number dropped is reported. Silent
    listwise deletion would turn "we could not measure it" into "it improved".
    """
    report: dict[str, Any] = {"metrics": {}, "dropped": {}}
    for metric in metrics:
        before_by_spec: dict[str, list[float]] = {}
        after_by_spec: dict[str, list[float]] = {}
        dropped = 0
        for spec, run in before.items():
            value = run.values.get(metric)
            if value is None:
                dropped += 1
                continue
            before_by_spec.setdefault(spec, []).append(float(value))
        for spec, run in after.items():
            value = run.values.get(metric)
            if value is None:
                dropped += 1
                continue
            after_by_spec.setdefault(spec, []).append(float(value))
        report["dropped"][metric] = dropped
        report["metrics"][metric] = paired_difference(
            before_by_spec, after_by_spec, n_boot=n_boot, seed=seed
        )
    return report


def summarise_arm(runs: dict[str, RunMetrics]) -> dict[str, Any]:
    """Mean and SD per metric for one arm, with the n it was computed over."""
    out: dict[str, Any] = {}
    for metric in METRICS:
        values = [
            float(run.values[metric])
            for run in runs.values()
            if run.values.get(metric) is not None
        ]
        out[metric] = {
            "n": len(values),
            "mean": _mean(values) if values else None,
            "sd": _sd(values) if len(values) > 1 else None,
        }
    return out
