r"""A simulation protocol that is frozen before any result exists.

The brief (section 8) asks for an ADEMP design (Morris, White & Crowther 2019),
written up with the Siepe et al. (2024) preregistration template, following
Boulesteix et al. (2013) on neutral comparisons, avoiding the questionable
research practices catalogued by Pawel, Kook & Reeve (2024), with the number of
replications set from a target Monte Carlo standard error and the protocol
HASHED before results exist.

This module is the hash and the arithmetic. It builds the record, checks that
the fields a reader needs are present, derives the replication count from a
stated target MCSE, and returns a canonical JSON document plus its SHA-256. The
hash is what makes "frozen" mean something: a protocol edited after the first
simulation run produces a different digest, and a results file can record the
digest it was run under.

Deliberately absent: any way to record a result. A protocol object cannot hold
success -- only the prediction of it.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from src.research.gap_discovery import GAP_TYPES, coverage_replications


class ProtocolError(ValueError):
    """A protocol is missing something a reader would need."""


#: The ADEMP components, in order. A protocol missing one is not ADEMP.
ADEMP_FIELDS: tuple[str, ...] = (
    "aims",
    "data_generating_mechanism",
    "estimands",
    "methods",
    "performance_measures",
)


@dataclass(frozen=True)
class PerformanceTarget:
    """One performance measure and the MCSE the plan is sized to.

    KNOWN LIMITATION: the replication formula implemented here is the
    proportion one, R = p(1-p)/MCSE^2, which is right for a coverage or error
    RATE and wrong for a mean-shaped measure (bias, RMSE), whose Monte Carlo SE
    is sd/sqrt(R). Applying this formula to a bias target with assumed_value
    0.5 asks for 10,000 replications from an assumption nobody made -- it
    happened while authoring docs/phase2, and the protocol there now sizes on
    coverage only. Mean-based sizing needs the DGP variance and is not
    implemented.
    """

    measure: str
    target_mcse: float
    assumed_value: float = 0.95

    def __post_init__(self) -> None:
        if not self.measure.strip():
            raise ProtocolError("a performance target needs a measure name")
        if self.target_mcse <= 0:
            raise ProtocolError(f"{self.measure}: target_mcse must be positive")
        if not 0.0 < self.assumed_value < 1.0:
            raise ProtocolError(
                f"{self.measure}: assumed_value must be a proportion in (0, 1)"
            )

    def replications(self) -> int:
        return coverage_replications(self.target_mcse, self.assumed_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "measure": self.measure,
            "target_mcse": self.target_mcse,
            "assumed_value": self.assumed_value,
            "replications_required": self.replications(),
        }


@dataclass(frozen=True)
class SimulationProtocol:
    """An ADEMP protocol, hashable and frozen.

    The fields do not include results on purpose. Freeze happens before the
    first simulation, and a frozen object that could carry a number would let
    the plan follow the result.
    """

    title: str
    gap_type: str
    aims: str
    data_generating_mechanism: str
    estimands: str
    methods: str
    performance_measures: tuple[PerformanceTarget, ...]
    seeds: tuple[int, ...]
    software: str
    gap_memo_sha256: str
    neutral_comparison: bool = True
    confounding_or_bias_scenarios: tuple[str, ...] = ()
    deviations_policy: str = (
        "Any deviation is recorded in the run log with the frozen digest, and a "
        "deviation found after the first result makes the run exploratory."
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("aims", "data_generating_mechanism", "estimands", "methods"):
            if not str(getattr(self, name) or "").strip():
                raise ProtocolError(f"ADEMP component '{name}' is required")
        if self.gap_type not in GAP_TYPES:
            raise ProtocolError(
                f"gap_type must be one of {list(GAP_TYPES)}, got {self.gap_type!r}"
            )
        if not self.performance_measures:
            raise ProtocolError(
                "performance_measures: a simulation with no target MCSE is "
                "sized by whatever ran"
            )
        if not self.seeds:
            raise ProtocolError("seeds: record them, or the run is not repeatable")
        if not self.gap_memo_sha256:
            raise ProtocolError(
                "gap_memo_sha256: a protocol without an approved gap memo is "
                "a method looking for a problem"
            )

    @property
    def replications(self) -> int:
        """The largest replication count any performance target requires."""
        return max(target.replications() for target in self.performance_measures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "gap_type": self.gap_type,
            "ademp": {
                "aims": self.aims,
                "data_generating_mechanism": self.data_generating_mechanism,
                "estimands": self.estimands,
                "methods": self.methods,
            },
            "performance_measures": [t.to_dict() for t in self.performance_measures],
            "replications": self.replications,
            "seeds": list(self.seeds),
            "software": self.software,
            "gap_memo_sha256": self.gap_memo_sha256,
            "neutral_comparison": self.neutral_comparison,
            "confounding_or_bias_scenarios": list(self.confounding_or_bias_scenarios),
            "deviations_policy": self.deviations_policy,
            "extra": dict(self.extra),
        }

    def canonical_json(self) -> str:
        """Stable serialisation: sorted keys, no insignificant whitespace."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        """SHA-256 of the canonical form. This is the freeze."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def frozen_record(self) -> dict[str, Any]:
        """What a results file records beside its numbers."""
        return {
            "protocol_sha256": self.digest(),
            "protocol": self.to_dict(),
        }


def verify_frozen(protocol: SimulationProtocol, digest: str) -> bool:
    """True when digest is the digest of this protocol.

    A run is allowed to proceed only when this returns True: a mismatch means
    the protocol changed after it was frozen.
    """
    return protocol.digest() == digest


def render_protocol(protocol: SimulationProtocol) -> str:
    """Human-readable protocol, ADEMP order, ending with the digest."""
    lines = [
        "# Simulation protocol: " + protocol.title,
        "",
        "**Gap type:** " + protocol.gap_type,
        "**Neutral comparison:** " + ("yes" if protocol.neutral_comparison else "no"),
        "**Gap memo:** " + protocol.gap_memo_sha256,
        "",
        "## A - Aims",
        protocol.aims,
        "",
        "## D - Data-generating mechanism",
        protocol.data_generating_mechanism,
        "",
        "## E - Estimands",
        protocol.estimands,
        "",
        "## M - Methods",
        protocol.methods,
        "",
        "## P - Performance measures",
    ]
    for target in protocol.performance_measures:
        lines.append(
            "- "
            + target.measure
            + ": target MCSE "
            + str(target.target_mcse)
            + ", assuming "
            + str(target.assumed_value)
            + " -> "
            + str(target.replications())
            + " replications"
        )
    lines += [
        "",
        "**Replications for the run:** " + str(protocol.replications),
        "**Seeds:** " + ", ".join(str(s) for s in protocol.seeds),
        "**Software:** " + protocol.software,
    ]
    if protocol.confounding_or_bias_scenarios:
        lines += ["", "## Scenarios"]
        lines += ["- " + s for s in protocol.confounding_or_bias_scenarios]
    lines += [
        "",
        "## Deviations",
        protocol.deviations_policy,
        "",
        "## Frozen digest",
        protocol.digest(),
        "",
        (
            "Any result reported under this protocol must record this digest. A "
            "protocol edited after the first run has a different one."
        ),
    ]
    return "\n".join(lines) + "\n"


def protocol_from_dict(
    data: dict[str, Any],
    *,
    performance_measures: Iterable[dict[str, Any]] | None = None,
) -> SimulationProtocol:
    """Rebuild a protocol from its serialised form.

    Used by the check that a results file's digest still matches the protocol
    it claims to have been run under.
    """
    ademp = data.get("ademp") or {}
    measures = list(performance_measures or data.get("performance_measures") or [])
    return SimulationProtocol(
        title=str(data.get("title") or ""),
        gap_type=str(data.get("gap_type") or ""),
        aims=str(ademp.get("aims") or ""),
        data_generating_mechanism=str(ademp.get("data_generating_mechanism") or ""),
        estimands=str(ademp.get("estimands") or ""),
        methods=str(ademp.get("methods") or ""),
        performance_measures=tuple(
            PerformanceTarget(
                measure=str(m.get("measure") or ""),
                target_mcse=float(m.get("target_mcse") or 0),
                assumed_value=float(m.get("assumed_value", 0.95)),
            )
            for m in measures
        ),
        seeds=tuple(int(s) for s in (data.get("seeds") or ())),
        software=str(data.get("software") or ""),
        gap_memo_sha256=str(data.get("gap_memo_sha256") or ""),
        neutral_comparison=bool(data.get("neutral_comparison", True)),
        confounding_or_bias_scenarios=tuple(
            str(s) for s in (data.get("confounding_or_bias_scenarios") or ())
        ),
        deviations_policy=str(data.get("deviations_policy") or ""),
        extra=dict(data.get("extra") or {}),
    )


def expand_crossed_factorial_grid(
    factorial_factors: dict[str, Iterable[Any]],
    *,
    include_null_baseline: bool = True,
    max_cells: int = 36,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Expand a multi-factor dictionary into crossed DGP cell IDs, per-cell parameter targets, and short/full labels.

    Resolves V10 Limitation `L4` (replacing 4-6 one-factor-at-a-time scenarios with
    12-36 crossed factorial cells while keeping deterministic snake_case IDs and
    publication-ready display labels).
    """
    import itertools
    import re

    clean_factors: list[tuple[str, list[Any]]] = []
    for k, vals in factorial_factors.items():
        fk = re.sub(r"[^a-z0-9_]+", "_", str(k).strip().lower()).strip("_")
        vlist = list(vals)
        if fk and vlist:
            clean_factors.append((fk, vlist))
    if not clean_factors:
        return (["null_baseline"] if include_null_baseline else []), {}, {}

    factor_names = [fk for fk, _ in clean_factors]
    level_lists = [vlist for _, vlist in clean_factors]

    cell_ids: list[str] = []
    cell_targets: dict[str, dict[str, Any]] = {}
    dgp_display_labels: dict[str, dict[str, str]] = {}

    if include_null_baseline:
        base_params = {fk: vlist[0] for fk, vlist in clean_factors}
        cell_ids.append("null_baseline")
        cell_targets["null_baseline"] = base_params
        dgp_display_labels["null_baseline"] = {
            "short": "Null Baseline",
            "full": "Well-Specified Null Baseline ("
            + ", ".join(f"{fk.upper()}={v}" for fk, v in base_params.items())
            + ")",
        }

    for combo in itertools.product(*level_lists):
        if len(cell_ids) >= max_cells:
            break
        params = dict(zip(factor_names, combo, strict=True))
        if include_null_baseline and params == cell_targets.get("null_baseline"):
            continue
        parts: list[str] = []
        short_parts: list[str] = []
        full_parts: list[str] = []
        for fk, val in params.items():
            v_str = str(val).replace(".", "p").replace("-", "m").lower()
            v_clean = re.sub(r"[^a-z0-9]+", "", v_str)
            short_fk = fk.split("_")[0][:4]
            parts.append(f"{short_fk}_{v_clean}")
            short_parts.append(f"{short_fk.upper()}={val}")
            full_parts.append(f"{fk.replace('_', ' ').title()}={val}")
        cid = "cell_" + "_".join(parts)
        cell_ids.append(cid)
        cell_targets[cid] = params
        dgp_display_labels[cid] = {
            "short": ", ".join(short_parts)[:22],
            "full": "; ".join(full_parts),
        }

    return cell_ids, cell_targets, dgp_display_labels


def resolve_display_label(
    raw_id: str,
    label_map: dict[str, Any] | None = None,
    *,
    mode: str = "full",
    max_short_len: int = 18,
) -> str:
    """Resolve an arm or DGP snake_case ID to its explicit `short` or `full` publication label."""
    if isinstance(label_map, dict) and raw_id in label_map:
        entry = label_map[raw_id]
        if isinstance(entry, dict):
            chosen = str(entry.get(mode) or entry.get("full") or entry.get("short") or "").strip()
            if chosen:
                return chosen[:max_short_len] if mode == "short" else chosen
        elif isinstance(entry, str) and entry.strip():
            s = entry.strip()
            return s[:max_short_len] if mode == "short" else s
    return ""

