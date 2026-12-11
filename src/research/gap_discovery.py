r"""Gap claims carry their evidence, or they are not gap claims.

The brief is blunt about this (section 8): "Nothing counts as a gap without that
nearest-neighbour memo and my sign-off." A memo that says "nobody has done X" is
an assertion; a memo that lists every paper which has done something adjacent,
what each one leaves open, and which of six gap types the remainder is, is an
argument somebody can check.

This module is the data structure and its validation. It does not search, rank
or judge -- those need a network and a model -- but it refuses to represent a
gap claim that is missing the part that makes it one.

Typing matters for the success criterion. Neutral comparison studies and narrow
setting transfers are attempted first because their success criteria are
verifiable; a "new estimand" needs a theorem and a proof somebody has checked.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

#: The six gap types the brief allows. Anything else is a research programme,
#: not a gap.
GAP_TYPES: tuple[str, ...] = (
    "setting_transfer",
    "assumption_relaxation",
    "new_estimand",
    "computational_improvement",
    "neutral_comparison",
    "software_tutorial",
)

#: Types whose success criterion is verifiable without a new theorem, and which
#: the brief says to start with.
EASIER_GAP_TYPES: tuple[str, ...] = ("neutral_comparison", "setting_transfer")

SIGNOFF_PENDING = "pending"
SIGNOFF_APPROVED = "approved"
SIGNOFF_REJECTED = "rejected"
SIGNOFF_STATES: tuple[str, ...] = (SIGNOFF_PENDING, SIGNOFF_APPROVED, SIGNOFF_REJECTED)


class GapMemoError(ValueError):
    """A gap memo is incomplete or malformed."""


@dataclass(frozen=True)
class NearestNeighbour:
    """One paper that already does something like the candidate contribution.

    "Leaves open" is the load-bearing field. A neighbour with nothing left
    open means the candidate is done, and the memo should say so rather than
    list the paper and move on.
    """

    citation: str
    contribution: str
    leaves_open: str
    resolves: Optional[str] = None  # arxiv id, doi or url, when known

    def __post_init__(self) -> None:
        if not self.citation.strip():
            raise GapMemoError("a nearest neighbour needs a citation")
        if not self.contribution.strip():
            raise GapMemoError(f"{self.citation}: contribution is empty")
        if not self.leaves_open.strip():
            raise GapMemoError(
                f"{self.citation}: 'leaves_open' is the point of the record -- "
                "say what this paper does not settle"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation": self.citation,
            "contribution": self.contribution,
            "leaves_open": self.leaves_open,
            "resolves": self.resolves,
        }


@dataclass(frozen=True)
class GapMemo:
    """A typed gap claim and the nearest-neighbour evidence for it."""

    candidate_contribution: str
    gap_type: str
    estimand: str
    assumptions: tuple[str, ...]
    failure_evidence: str
    nearest_neighbours: tuple[NearestNeighbour, ...]
    what_simulation_would_show: str
    what_real_data_would_show: str
    success_criteria: tuple[str, ...]
    kill_criteria: tuple[str, ...]
    when_the_new_method_should_not_win: tuple[str, ...] = ()
    sign_off: str = SIGNOFF_PENDING
    sign_off_note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gap_type not in GAP_TYPES:
            raise GapMemoError(
                f"gap_type must be one of {list(GAP_TYPES)}, got {self.gap_type!r}"
            )
        if self.sign_off not in SIGNOFF_STATES:
            raise GapMemoError(
                f"sign_off must be one of {list(SIGNOFF_STATES)}, "
                f"got {self.sign_off!r}"
            )
        for name in ("candidate_contribution", "estimand", "failure_evidence",
                     "what_simulation_would_show", "what_real_data_would_show"):
            if not str(getattr(self, name)).strip():
                raise GapMemoError(f"{name} is required and empty")
        if not self.assumptions:
            raise GapMemoError("assumptions: a contribution without them is a slogan")
        if not self.success_criteria:
            raise GapMemoError(
                "success_criteria: a study that cannot succeed cannot fail either"
            )
        if not self.kill_criteria:
            raise GapMemoError("kill_criteria: say in advance what would end it")
        if not self.nearest_neighbours:
            raise GapMemoError(
                "nearest_neighbours: no gap without the memo (brief section 8)"
            )

    @property
    def is_easy_mode(self) -> bool:
        return self.gap_type in EASIER_GAP_TYPES

    @property
    def may_proceed(self) -> bool:
        """Nothing starts until the owner has approved the gap."""
        return self.sign_off == SIGNOFF_APPROVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_contribution": self.candidate_contribution,
            "gap_type": self.gap_type,
            "estimand": self.estimand,
            "assumptions": list(self.assumptions),
            "failure_evidence": self.failure_evidence,
            "nearest_neighbours": [n.to_dict() for n in self.nearest_neighbours],
            "what_simulation_would_show": self.what_simulation_would_show,
            "what_real_data_would_show": self.what_real_data_would_show,
            "success_criteria": list(self.success_criteria),
            "kill_criteria": list(self.kill_criteria),
            "when_the_new_method_should_not_win": list(
                self.when_the_new_method_should_not_win
            ),
            "sign_off": self.sign_off,
            "sign_off_note": self.sign_off_note,
            "extra": dict(self.extra),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def render_memo(memo: GapMemo) -> str:
    """A readable memo, in the order a reader needs to judge it."""
    lines = [
        "# Gap memo",
        "",
        f"**Gap type:** {memo.gap_type}"
        + ("  (verifiable success criterion)" if memo.is_easy_mode else ""),
        f"**Sign-off:** {memo.sign_off}"
        + (f" - {memo.sign_off_note}" if memo.sign_off_note else ""),
        "",
        "## Candidate contribution",
        memo.candidate_contribution,
        "",
        f"**Estimand:** {memo.estimand}",
        "",
        "## Assumptions",
    ]
    lines += [f"- {a}" for a in memo.assumptions]
    lines += [
        "",
        "## Evidence that current methods fail",
        memo.failure_evidence,
        "",
        "## Nearest neighbours (what each leaves open)",
    ]
    for neighbour in memo.nearest_neighbours:
        lines.append(f"- **{neighbour.citation}** - {neighbour.contribution}")
        lines.append(f"  - leaves open: {neighbour.leaves_open}")
        if neighbour.resolves:
            lines.append(f"  - {neighbour.resolves}")
    lines += [
        "",
        "## What the study would show",
        f"- Simulation: {memo.what_simulation_would_show}",
        f"- Real data: {memo.what_real_data_would_show}",
        "",
        "## Success criteria",
    ]
    lines += [f"- {c}" for c in memo.success_criteria]
    lines += ["", "## Kill criteria"]
    lines += [f"- {c}" for c in memo.kill_criteria]
    if memo.when_the_new_method_should_not_win:
        lines += ["", "## When the new method should NOT win"]
        lines += [f"- {c}" for c in memo.when_the_new_method_should_not_win]
    return "\n".join(lines) + "\n"


def coverage_replications(
    target_mcse: float,
    coverage: float = 0.95,
    *,
    minimum: int = 100,
) -> int:
    """Replications needed for a Monte Carlo SE on coverage.

    MCSE of an estimated coverage p is sqrt(p(1-p)/R), so
    R = p(1-p)/mcse^2. The brief's worked figure -- 0.005 at 95% coverage
    needs about 1,900 -- is this formula, and a test pins it: 0.95*0.05/0.005^2
    = 1900. Rounded UP, because a plan that says 1900 and reports 1899 has
    quietly missed its own criterion.
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between 0 and 1")
    if target_mcse <= 0:
        raise ValueError("target_mcse must be positive")
    import math

    # round(..., 9) first: 0.95*0.05/0.005**2 is 1900.0000000000002 in binary
    # floating point, and a ceil on that reports 1901 -- a plan that misses the
    # brief's own worked figure by one replication for no reason.
    exact = round(coverage * (1.0 - coverage) / target_mcse**2, 9)
    return max(minimum, int(math.ceil(exact)))


def summarise_gap_types(memos: Iterable[GapMemo]) -> dict[str, int]:
    """Count of candidate gaps per type, for the trend-scan report."""
    counts: dict[str, int] = {gap: 0 for gap in GAP_TYPES}
    for memo in memos:
        counts[memo.gap_type] = counts.get(memo.gap_type, 0) + 1
    return counts
