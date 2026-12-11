"""Before/after matrix for the release decision (audit issue 1).

Runs the pre-change decision expression and the post-change
:func:`src.release.decide_release` over the same scenario grid and prints both
verdicts side by side. Deterministic, offline, no model, no run directory.

The "before" logic is reproduced verbatim from the expression that shipped
in ``Orchestrator._run_verifying`` at commit 1aeaead:

    if blocking_codes: blockers = [f for f in criticals if f.code in blocking_codes]
    elif blocking:     blockers = criticals
    else:              blockers = []
    released = not blockers
    reason = "clean" if released and not criticals and not gate_failed and not unverified
             else "; ".join(...) or "clean"

Usage::

    python scripts/release_matrix.py            # human table
    python scripts/release_matrix.py --json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from src.release import decide_release


@dataclass(frozen=True)
class Scenario:
    name: str
    criticals: tuple[str, ...] = ()
    blocking_hit: tuple[str, ...] = ()
    battery_error: str | None = None
    gate: dict[str, Any] | None = None
    unverified: bool = False
    errors: tuple[str, ...] = ()
    enabled: bool = True
    blocking_mode: str = "codes"


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("clean"),
    Scenario("3 critical findings, advisory mode", criticals=("INV_A", "INV_B", "INV_C")),
    Scenario(
        "critical finding + no PDF (blocking code)",
        criticals=("INV_LATEX_NO_PDF",),
        blocking_hit=("INV_LATEX_NO_PDF",),
    ),
    Scenario("invariant battery crashed", battery_error="RuntimeError: bad json"),
    Scenario("review gate failed", gate={"passed": False, "final_score": 4.25}),
    Scenario("review gate crashed", gate={"error": "LSAR_HOME unset", "passed": False}),
    Scenario("critic never reached PASS", unverified=True),
    Scenario("2 errors recorded in ctx.errors", errors=("boom", "bang")),
    Scenario("verification disabled", enabled=False),
    Scenario(
        "everything at once",
        criticals=("INV_A",),
        battery_error="RuntimeError: bad json",
        gate={"passed": False, "final_score": 4.0},
        unverified=True,
        errors=("boom",),
    ),
)


def before(s: Scenario) -> tuple[bool, str]:
    """The shipped expression, reproduced."""
    criticals = list(s.criticals)
    if s.blocking_mode == "codes":
        blockers = [c for c in criticals if c in s.blocking_hit]
    elif s.blocking_mode == "all":
        blockers = criticals
    else:
        blockers = []
    released = not blockers
    gate_failed = (s.gate or {}).get("passed") is False
    # The pre-change code never looked at battery_error or ctx.errors at all.
    if released and not criticals and not gate_failed and not s.unverified:
        reason = "clean"
    else:
        reason = "; ".join(
            filter(
                None,
                [
                    f"{len(criticals)} critical invariant finding(s)" if criticals else "",
                    "review gate did not pass" if gate_failed else "",
                    "critic verdict was not PASS" if s.unverified else "",
                ],
            )
        ) or "clean"
    return released, reason


def after(s: Scenario) -> tuple[bool, str, str]:
    decision = decide_release(
        critical_findings=s.criticals,
        blocking_codes_hit=s.blocking_hit if s.blocking_mode == "codes" else s.criticals,
        battery_error=s.battery_error,
        review_gate=s.gate,
        critic_unverified=s.unverified,
        run_errors=s.errors,
        verification_enabled=s.enabled,
    )
    return decision.released, decision.reason, decision.status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    rows = []
    for s in SCENARIOS:
        b_released, b_reason = before(s)
        a_released, a_reason, a_status = after(s)
        rows.append(
            {
                "scenario": s.name,
                "before_released": b_released,
                "before_reason": b_reason,
                "after_released": a_released,
                "after_status": a_status,
                "after_reason": a_reason,
                "changed": (b_released, b_reason) != (a_released, a_reason),
            }
        )

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    width = max(len(r["scenario"]) for r in rows)
    print(f"{'scenario'.ljust(width)}  before           after")
    print(f"{'-' * width}  ------           -----")
    for r in rows:
        b = ("RELEASED" if r["before_released"] else "blocked").ljust(8)
        a = ("RELEASED" if r["after_released"] else "blocked").ljust(8)
        flag = "  <-- CHANGED" if r["changed"] else ""
        print(f"{r['scenario'].ljust(width)}  {b} clean={r['before_reason'] == 'clean'!s:<5}  {a} {r['after_status']}{flag}")
    n_changed = sum(1 for r in rows if r["changed"])
    print()
    print(f"{n_changed} of {len(rows)} scenarios change verdict or reason.")
    print(
        "Pre-change 'clean' labels:",
        sum(1 for r in rows if r["before_reason"] == "clean"),
        "-> post-change:",
        sum(1 for r in rows if r["after_reason"] == "clean"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
