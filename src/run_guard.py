"""Phase 1j WP-T T3: the per-run spend and call guard.

Before every LLM call in a run, the guard checks the run's own cost ledger
(token_usage.jsonl) and stops the run cleanly when either limit is passed:

* spend greater than pipeline.cost_budget_usd (default $1.50), each call
  priced at the rate of the hour its timestamp records (src.cost);
* 400 (pipeline.max_llm_calls) billed calls already made;
* any call src.cost cannot price (the model is missing from config.yaml
  pricing.per_million_tokens). An unpriced call used to add $0, so a run
  could pass the dollar limit unseen; unknown is not clean, so it stops the
  run like a limit does (T5, 2026-11-06).

Both limits live in config.yaml's pipeline block, so a smoke-round config
generated from it inherits them. The limits are a tightening of the old
after-the-fact warning in Orchestrator._check_cost: that warning never
stopped anything and used a $5.00 budget.

A stop raises RunGuardStop (a BaseException, so a stage's broad
"except Exception" cannot swallow it) and the orchestrator turns it into a
terminal ABORTED state with a run_guard record in run_status.json. The stop
never deletes anything already written. A stopped run is not released.

The state is rebuilt from the run's own token ledger, so a resumed run keeps
the spend and calls it already has. The two call paths that write the run's
token_usage.jsonl (every agent's BaseAgent.call_llm and the review gate's
revision call) report each billed call here; the audit in
runs/phase1j_run_guard.md lists the other in-run model call sites this task
found and made count (the literature-relevance judge and the
citation-fidelity judge).

The LSAR reviewer's own Claude calls are a separate ledger
(lsar_review/*/token_usage.json, priced in run_cost.json under the Claude API
cap) and are not rows of the run's token_usage.jsonl, so they are not counted
here; the 1i configs and config.yaml leave the review gate off.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from src import cost as cost_mod

#: Defaults: the owner's T3 limits when a config names neither.
DEFAULT_MAX_COST_USD = 1.50
DEFAULT_MAX_CALLS = 400

#: The stop reasons a run_guard block records: the two limits and an
#: unpriceable call (unknown spend is not clean -- Phase 1j T5).
LIMIT_COST = "cost"
LIMIT_CALLS = "calls"
LIMIT_UNPRICED = "unpriced"


def stage_label(stage: Any) -> str:
    """The stage name without its PipelineState. prefix (for records/reports)."""
    text = str(stage or "")
    return text.split(".")[-1] if text.startswith("PipelineState.") else text


@dataclass(frozen=True)
class GuardLimits:
    """The two per-run limits; None disables one."""

    max_cost_usd: float | None
    max_calls: int | None

    @property
    def enabled(self) -> bool:
        return self.max_cost_usd is not None or self.max_calls is not None


def _limit(block: dict, key: str, default, cast) -> Any:
    if key not in block:
        return default
    value = block[key]
    if value is None:
        return None
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def limits_from_config(config: dict | None) -> GuardLimits:
    """Read the limits from pipeline.cost_budget_usd and pipeline.max_llm_calls.

    Absent keys take the production defaults, so a run config that predates
    T3 is still guarded. An explicit null disables that limit.
    """
    pipeline = (config or {}).get("pipeline") or {}
    if not isinstance(pipeline, dict):
        pipeline = {}
    return GuardLimits(
        max_cost_usd=_limit(pipeline, "cost_budget_usd", DEFAULT_MAX_COST_USD, float),
        max_calls=_limit(pipeline, "max_llm_calls", DEFAULT_MAX_CALLS, int),
    )


class RunGuardStop(BaseException):
    """The run passed a per-run limit; raised in place of the next LLM call.

    Deliberately a BaseException: the stage methods catch Exception broadly
    (a revision failure falls back to WRITING, a finalize failure becomes a
    release signal), and a budget stop must not be reclassified as one of
    those recoverable failures.
    """

    def __init__(
        self,
        *,
        limit: str,
        spend_usd: float,
        calls: int,
        max_cost_usd: float | None,
        max_calls: int | None,
        stage: str | None = None,
        agent: str | None = None,
        timestamp: str | None = None,
        unpriced_models: list | None = None,
    ) -> None:
        self.limit = limit
        self.spend_usd = float(spend_usd)
        self.calls = int(calls)
        self.max_cost_usd = max_cost_usd
        self.max_calls = max_calls
        self.stage = stage_label(stage) if stage else None
        self.agent = str(agent) if agent else None
        self.timestamp = timestamp or datetime.now(UTC).isoformat()
        self.unpriced_models: list = sorted(
            {str(model) for model in (unpriced_models or [])}
        )
        super().__init__(self.reason)

    @property
    def reason(self) -> str:
        """One line an operator or a report can print as the run's reason."""
        if self.limit == LIMIT_CALLS:
            detail = "call limit " + str(self.max_calls) + " calls"
            where = " after " + str(self.calls) + " calls"
        elif self.limit == LIMIT_UNPRICED:
            models = ", ".join(self.unpriced_models) or "?"
            detail = "unpriced call (" + models + " has no rate in pricing)"
            where = " with measured spend $" + format(self.spend_usd, ".4f")
        else:
            detail = "cost limit $" + format(self.max_cost_usd or 0.0, ".2f")
            where = " with measured spend $" + format(self.spend_usd, ".4f")
        at = ""
        if self.stage:
            at = " at stage " + self.stage
        if self.agent:
            at += " (before " + self.agent + "'s call)"
        return "run_guard: stopped on the " + detail + where + at

    def to_dict(self) -> dict[str, Any]:
        return {
            "stopped": True,
            "limit": self.limit,
            "reason": self.reason,
            "spend_usd": round(self.spend_usd, 6),
            "calls": self.calls,
            "max_cost_usd": self.max_cost_usd,
            "max_calls": self.max_calls,
            "stage": self.stage,
            "agent": self.agent,
            "time": self.timestamp,
            "unpriced_models": list(self.unpriced_models),
        }


def load_guard_usage(output_dir: str | None) -> list:
    """The run's own usage rows, from token_usage.jsonl or the checkpoint copy.

    No LSAR rows: the reviewer's ledger is a separate, separately capped spend.
    The checkpoint is used only when it holds more rows than the jsonl (the
    documented crash/truncation recovery path), so a resumed run keeps every
    call it already made.
    """
    if not output_dir:
        return []
    jsonl = cost_mod.load_usage(output_dir)
    checkpoint = cost_mod.load_usage_from_checkpoint(output_dir)
    return checkpoint if len(checkpoint) > len(jsonl) else jsonl


class RunGuard:
    """Count the run's billed calls, price them, and stop at a limit."""

    def __init__(
        self,
        output_dir: str | None,
        config: dict | None = None,
        limits: GuardLimits | None = None,
    ) -> None:
        self.output_dir = str(output_dir) if output_dir else ""
        self._lock = threading.RLock()
        self.limits = limits if limits is not None else limits_from_config(config)
        self.pricing = cost_mod.load_pricing(config or {})
        self.usages = load_guard_usage(self.output_dir)
        self.calls = len(self.usages)
        self.cost_usd = 0.0
        self.unpriced_models: set[str] = set()
        for usage in self.usages:
            self._add_cost(usage)

    # -- state ---------------------------------------------------------

    def _add_cost(self, usage: Any) -> float | None:
        cost = cost_mod.cost_usd(usage, self.pricing)
        if cost is None:
            self.unpriced_models.add(str(getattr(usage, "model", "?")))
            return None
        self.cost_usd += cost
        return cost

    def observe(self, usage: Any) -> float:
        """Count one billed call and add its priced cost; stop if it is unpriced.

        A model missing from config.yaml's price table used to count as $0.00
        here, which reads exactly like a cheap call and could let the run pass
        the dollar limit unseen. Unknown is not clean: the call is already
        written to token_usage.jsonl and counted, and the stop is raised at
        once (Phase 1j T5). This is enforced even when both dollar/call limits
        are disabled: the guard's other job is a ledger it can price.
        """
        with self._lock:
            if self.output_dir and os.path.isfile(
                os.path.join(self.output_dir, cost_mod.USAGE_FILENAME)
            ):
                self._sync_from_ledger()
                priced = cost_mod.cost_usd(usage, self.pricing)
                if priced is None:
                    self.unpriced_models.add(str(getattr(usage, "model", "?")))
                    raise self._unpriced_stop(
                        stage=getattr(usage, "stage", None),
                        agent=getattr(usage, "agent", None),
                    )
                return priced
            self.calls += 1
            priced = self._add_cost(usage)
            if priced is None:
                raise self._unpriced_stop(
                    stage=getattr(usage, "stage", None),
                    agent=getattr(usage, "agent", None),
                )
            return priced

    def _unpriced_stop(self, stage: Any = None, agent: Any = None) -> RunGuardStop:
        """The clean stop for a call that cannot be priced."""
        return RunGuardStop(
            limit=LIMIT_UNPRICED,
            spend_usd=self.cost_usd,
            calls=self.calls,
            max_cost_usd=self.limits.max_cost_usd,
            max_calls=self.limits.max_calls,
            stage=stage,
            agent=agent,
            unpriced_models=sorted(self.unpriced_models),
        )

    def _sync_from_ledger(self) -> None:
        """Pick up rows written without observe, and any resume this guard missed.

        The jsonl is append-only during a run, so it can only grow. Keeping
        the in-memory counts when the file holds fewer rows means a lost or
        truncated file cannot quietly lower the guard.
        """
        if not self.output_dir:
            return
        usages = cost_mod.load_usage(self.output_dir)
        if len(usages) <= self.calls:
            return
        cost = 0.0
        unpriced: set[str] = set()
        for usage in usages:
            priced = cost_mod.cost_usd(usage, self.pricing)
            if priced is None:
                unpriced.add(str(getattr(usage, "model", "?")))
            else:
                cost += priced
        self.usages = usages
        self.calls = len(usages)
        self.cost_usd = cost
        self.unpriced_models = unpriced

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "spend_usd": round(self.cost_usd, 6),
                "max_cost_usd": self.limits.max_cost_usd,
                "max_calls": self.limits.max_calls,
                "unpriced_models": sorted(self.unpriced_models),
            }

    # -- enforcement ---------------------------------------------------

    def before_call(self, stage: str | None = None, agent: str | None = None) -> None:
        """Stop the run before the next LLM call when a stop condition holds.

        An unpriceable row is checked first (unknown spend makes the dollar
        total a lower bound, so that is the stop worth reporting) and is
        enforced even when both limits are disabled.
        """
        with self._lock:
            self._sync_from_ledger()
            if self.unpriced_models:
                raise self._unpriced_stop(stage=stage, agent=agent)
            if not self.limits.enabled:
                return
            if self.limits.max_cost_usd is not None and self.cost_usd > self.limits.max_cost_usd:
                raise RunGuardStop(
                    limit=LIMIT_COST,
                    spend_usd=self.cost_usd,
                    calls=self.calls,
                    max_cost_usd=self.limits.max_cost_usd,
                    max_calls=self.limits.max_calls,
                    stage=stage,
                    agent=agent,
                )
            if self.limits.max_calls is not None and self.calls >= self.limits.max_calls:
                raise RunGuardStop(
                    limit=LIMIT_CALLS,
                    spend_usd=self.cost_usd,
                    calls=self.calls,
                    max_cost_usd=self.limits.max_cost_usd,
                    max_calls=self.limits.max_calls,
                    stage=stage,
                    agent=agent,
                )


# ---------------------------------------------------------------------------
# run_status.json
# ---------------------------------------------------------------------------


def _read_status(output_dir: str) -> dict:
    path = os.path.join(output_dir, "run_status.json")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _guard_signal(stop: RunGuardStop) -> dict[str, Any]:
    if stop.limit == LIMIT_COST:
        code = "run_guard_cost"
    elif stop.limit == LIMIT_CALLS:
        code = "run_guard_calls"
    else:
        code = "run_guard_unpriced"
    return {"code": code, "text": stop.reason, "blocking": True, "count": 1}


def write_stop_status(
    output_dir: str,
    stop: RunGuardStop,
    *,
    terminal_state: str = "ABORTED",
    errors: list | None = None,
    swallowed_host_errors: list | None = None,
) -> dict[str, Any]:
    """Record the stop in run_status.json; nothing already there is removed.

    Merges into an existing status (a resumed run may already carry one) and
    writes the release decision as blocked / not released. Returns the payload
    written.
    """
    path = os.path.join(output_dir, "run_status.json")
    status = _read_status(output_dir)
    record = stop.to_dict()

    status["schema_version"] = str(status.get("schema_version") or "1f")
    status["released"] = False
    status["reason"] = stop.reason
    status["terminal_state"] = terminal_state
    status["status_written_by"] = "run_guard"
    status["timestamp"] = stop.timestamp
    status["run_guard"] = record
    status["run_dir"] = status.get("run_dir") or output_dir
    if errors is not None:
        existing = status.get("errors")
        if not isinstance(existing, list):
            existing = []
        existing.extend(str(item) for item in errors)
        status["errors"] = existing
    if swallowed_host_errors is not None:
        # The trial of 2026-11-18: errors a host check caught and went on
        # (Orchestrator._note_swallowed_error). This writer carries the run's
        # list like the two others; the terminal writer leaves a status this
        # one wrote alone.
        status["swallowed_host_errors"] = list(swallowed_host_errors)
    status.setdefault("invariant_counts", {})
    status.setdefault("invariant_codes", [])

    release = status.get("release")
    if not isinstance(release, dict):
        release = {}
    signals = release.get("signals")
    if not isinstance(signals, list):
        signals = []
    signal = _guard_signal(stop)
    if not any(
        isinstance(item, dict) and item.get("code") == signal["code"] for item in signals
    ):
        signals.append(signal)
    release.update(
        {
            "status": "blocked",
            "released": False,
            "reason": stop.reason,
            "signals": signals,
            "fail_closed_on": list(release.get("fail_closed_on") or []),
            "blocked_by": [
                str(item.get("code"))
                for item in signals
                if isinstance(item, dict) and item.get("blocking")
            ],
        }
    )
    status["release"] = release

    os.makedirs(output_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2, default=str)
    os.replace(tmp, path)
    return status


def guard_stop_from_status(status: dict | None) -> dict | None:
    """The run_guard block of a run_status payload, when the run stopped."""
    if not isinstance(status, dict):
        return None
    block = status.get("run_guard")
    return block if isinstance(block, dict) and block.get("stopped") else None
