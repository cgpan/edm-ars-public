"""K1 — token metering and cost accounting.

Every run before 2026-08-08 logged a single ``tokens_used`` number per
LLM call: prompt and completion SUMMED. That cannot be costed, because
input and output are priced differently (typically 3-5x apart), and
DeepSeek prices a cache HIT on input at a fraction of a cache miss. A
per-run dollar figure derived from the sum would have been a modelled
number wearing the clothes of a measured one.

This module records what the provider actually reports — prompt,
completion, cached-input and reasoning tokens, per call, per agent —
and converts it to USD using rates that live in ``config.yaml`` rather
than in code, so a rate change is a config edit and never a silent
constant drift.

Design rules:
- Rates come from config. An unpriced model yields ``None`` cost, never
  a guess. A run that cannot be priced says so.
- Token counts are ground truth and are stored raw, so a later rate
  correction re-prices historical runs without re-running them.
- Metering is best-effort at the call site: a provider that omits usage
  must never break the pipeline.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

#: Filename written per run, one JSON object per LLM call.
USAGE_FILENAME = "token_usage.jsonl"
#: Aggregated summary written at the end of a run.
SUMMARY_FILENAME = "run_cost.json"


@dataclass
class TokenUsage:
    """One LLM call's measured usage."""

    agent: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Input tokens served from the provider's prompt cache. Priced far
    #: below a cache miss on DeepSeek, so keeping them separate is the
    #: difference between a real cost and a pessimistic one.
    cached_prompt_tokens: int = 0
    #: Reasoning/thinking tokens where the provider reports them
    #: separately; they bill as output.
    reasoning_tokens: int = 0
    stage: Optional[str] = None
    timestamp: Optional[str] = None
    #: Anthropic prompt-cache write tokens (``cache_creation_input_tokens``),
    #: billed at ``cache_write`` (default 1.25x base input for 5-min TTL).
    #: Appended at the end to preserve positional-argument compatibility.
    cache_creation_tokens: int = 0
    #: Optional backend & billing-mode annotations for subscription CLI calls.
    backend: Optional[str] = None
    billing_mode: Optional[str] = None
    estimated_api_equivalent_cost_usd: Optional[float] = None
    request_id: Optional[str] = None
    claude_code_version: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        d = asdict(self)
        for opt_key in (
            "backend",
            "billing_mode",
            "estimated_api_equivalent_cost_usd",
            "request_id",
            "claude_code_version",
        ):
            if d.get(opt_key) is None:
                d.pop(opt_key, None)
        d["total_tokens"] = self.total_tokens
        return d


def extract_usage(
    response: Any, agent: str, model: str, provider: str
) -> TokenUsage:
    """Pull usage off a provider response object.

    Handles the OpenAI-compatible shape (``usage.prompt_tokens``) and the
    Anthropic shape (``usage.input_tokens``). Anything missing reads as
    zero rather than raising — a metering failure must not cost a run.
    """
    usage = getattr(response, "usage", None)
    out = TokenUsage(agent=agent, model=model, provider=provider)
    if usage is None:
        return out

    def _get(*names: str) -> int:
        for n in names:
            v = getattr(usage, n, None)
            if v is None and isinstance(usage, dict):
                v = usage.get(n)
            if isinstance(v, (int, float)):
                return int(v)
        return 0

    # DeepSeek reports cache hits at the top level; OpenAI nests them
    # under prompt_tokens_details.cached_tokens; Anthropic reports
    # cache_read_input_tokens and cache_creation_input_tokens separately from
    # uncached-only input_tokens.
    cached = _get("prompt_cache_hit_tokens", "cache_read_input_tokens")
    if not cached:
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = int(getattr(details, "cached_tokens", 0) or 0)
    cache_creation = _get("cache_creation_input_tokens", "cache_creation_tokens")

    has_prompt_tokens = (
        getattr(usage, "prompt_tokens", None) is not None
        or (isinstance(usage, dict) and usage.get("prompt_tokens") is not None)
    )
    if has_prompt_tokens:
        # OpenAI / DeepSeek / Gemini: prompt_tokens is already total input.
        out.prompt_tokens = _get("prompt_tokens")
    else:
        # Anthropic Messages API: input_tokens is uncached-only, disjoint from
        # cache_read_input_tokens and cache_creation_input_tokens. Normalize
        # prompt_tokens to TOTAL input tokens so every TokenUsage row across
        # providers, LSAR, and falsifier ledgers obeys one uniform invariant:
        #   uncached = prompt_tokens - cached_prompt_tokens - cache_creation_tokens.
        out.prompt_tokens = _get("input_tokens") + cached + cache_creation
    out.completion_tokens = _get("completion_tokens", "output_tokens")
    out.cached_prompt_tokens = cached
    out.cache_creation_tokens = cache_creation
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        out.reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
    return out


# ---------------------------------------------------------------------------
# Phase 1j WP1: time-of-day prices
# ---------------------------------------------------------------------------
#
# DeepSeek bills by the hour a call is made: peak hours are 01:00-04:00 and
# 06:00-10:00 UTC, Monday to Friday, excluding Chinese public holidays, at
# twice the off-peak rate (https://api-docs.deepseek.com/quick_start/pricing/,
# fetched 2026-11-06). Before 1j config.yaml carried one rate per model, 2-4x
# below the list price, so the 1i batch reported US$5.04 for US$16.36 spent.
# config.yaml now holds the off-peak rate under per_million_tokens and the
# peak rate and windows under pricing.peak; every call is priced at the rate
# of the hour its timestamp records. A call with no timestamp (the reviewer's
# own rows) is priced at the peak rate, so an unknown hour can only overstate.


def _parse_hhmm(text: str) -> int:
    hours, minutes = str(text).strip().split(":")
    return int(hours) * 60 + int(minutes)


@dataclass
class PeakRules:
    """When a provider's peak rate applies, and the peak rates themselves."""

    windows: list = field(default_factory=list)  # [(start_minute, end_minute)] in UTC
    weekdays: tuple = (0, 1, 2, 3, 4)
    holidays: tuple = ()  # ISO dates (UTC) that are off-peak all day
    rates: dict = field(default_factory=dict)  # model -> {input, cached_input, output}

    @classmethod
    def from_config(cls, block: Optional[dict]) -> Optional["PeakRules"]:
        if not isinstance(block, dict):
            return None
        tz = str(block.get("timezone") or "UTC").upper()
        if tz != "UTC":
            raise ValueError("pricing.peak.timezone must be UTC (got " + tz + ")")
        windows = []
        for item in block.get("windows") or []:
            start, end = str(item).split("-")
            windows.append((_parse_hhmm(start), _parse_hhmm(end)))
        return cls(
            windows=windows,
            weekdays=tuple(int(day) for day in (block.get("weekdays") or (0, 1, 2, 3, 4))),
            holidays=tuple(str(day) for day in (block.get("holidays") or ())),
            rates=dict(block.get("per_million_tokens") or {}),
        )

    @staticmethod
    def _utc(moment: datetime) -> datetime:
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    def is_peak(self, moment: datetime) -> bool:
        at = self._utc(moment)
        if at.weekday() not in self.weekdays or at.date().isoformat() in self.holidays:
            return False
        minute = at.hour * 60 + at.minute
        return any(start <= minute < end for start, end in self.windows)

    def next_peak(self, moment: datetime) -> Optional[datetime]:
        """The start of the next peak window at or after moment (None if none in 14 days)."""
        at = self._utc(moment).replace(second=0, microsecond=0)
        for _ in range(14 * 24 * 60 // 15):
            if self.is_peak(at):
                return at
            at += timedelta(minutes=15 - at.minute % 15)
        return None

    def next_offpeak(self, moment: datetime) -> datetime:
        at = self._utc(moment).replace(second=0, microsecond=0)
        while self.is_peak(at):
            at += timedelta(minutes=1)
        return at


class Pricing(dict):
    """Off-peak rates keyed by model, with the peak rules attached as .peak.

    A plain dict to every caller that only reads rates; cost_usd() reads .peak.
    """

    peak: Optional[PeakRules] = None
    source: str = ""


def root_config() -> dict:
    """The repo-root config.yaml (rates are a property of the provider, not a run)."""
    import yaml

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def call_period(usage: "TokenUsage", pricing: dict) -> str:
    """'peak', 'offpeak' or 'unknown' (no timestamp) for one call, or 'flat'.

    'flat' means the model has no time-of-day rate (the Claude API).
    """
    rules = getattr(pricing, "peak", None)
    if rules is None or usage.model not in rules.rates:
        return "flat"
    if not usage.timestamp:
        return "unknown"
    try:
        moment = datetime.fromisoformat(str(usage.timestamp).replace("Z", "+00:00"))
    except ValueError:
        return "unknown"
    return "peak" if rules.is_peak(moment) else "offpeak"


def load_pricing(config: dict) -> "Pricing":
    """Per-1M-token USD rates from config, keyed by model id.

    Shape (config.yaml)::

        pricing:
          currency: USD
          per_million_tokens:
            deepseek-flash:   {input: 0.07, cached_input: 0.028, output: 0.42}
            deepseek-v4-flash: {input: 0.07, cached_input: 0.007, output: 0.28}

    Returns an empty dict when unconfigured, which makes every cost
    ``None`` — deliberately. A missing rate must surface as "not priced",
    not as zero dollars.

    Falls back to the repo-root ``config.yaml`` when the active (often
    per-run) config carries no pricing block. A rate is a property of
    the PROVIDER, not of one run, so every run config would otherwise
    have to repeat it — and the one that forgot would silently report
    an unpriced run.
    """
    block = (config or {}).get("pricing") or {}
    rates = block.get("per_million_tokens") or {}
    if not rates:
        try:
            block = (root_config().get("pricing") or {})
            rates = block.get("per_million_tokens") or {}
        except Exception:  # noqa: BLE001 — unpriced is a valid outcome
            return Pricing()
    pricing = Pricing(rates)
    # Phase 1j WP1: the time-of-day rules travel with the rates they modify.
    pricing.peak = PeakRules.from_config(block.get("peak"))
    pricing.source = str(block.get("source") or "")
    return pricing


def _raw_rate_cost_usd(usage: TokenUsage, pricing: dict) -> Optional[float]:
    """API list-rate USD for one call, or None when the model has no configured rate."""
    rates = (pricing or {}).get(usage.model)
    if not rates:
        return None
    if call_period(usage, pricing) in ("peak", "unknown"):
        rates = pricing.peak.rates.get(usage.model, rates)  # type: ignore[union-attr]
    total_input_tokens = max(int(usage.prompt_tokens or 0), 0)
    cached_tokens = max(int(usage.cached_prompt_tokens or 0), 0)
    cache_creation_tokens = max(int(usage.cache_creation_tokens or 0), 0)
    completion_tokens = max(int(usage.completion_tokens or 0), 0)
    uncached = max(
        total_input_tokens - cached_tokens - cache_creation_tokens, 0
    )
    # Optional tiered long-context rates (e.g. Claude Haiku 5.5 > 100K tokens).
    threshold = rates.get("long_context_threshold")
    long_rates = rates.get("long_context")
    if (
        isinstance(threshold, (int, float))
        and threshold > 0
        and isinstance(long_rates, dict)
        and total_input_tokens > threshold
    ):
        rates = {**rates, **long_rates}
    input_rate = float(rates.get("input", 0.0))
    cached_rate = float(rates.get("cached_input", input_rate))
    cache_write_rate = float(rates.get("cache_write", input_rate * 1.25))
    output_rate = float(rates.get("output", 0.0))
    total = (
        uncached * input_rate
        + cache_creation_tokens * cache_write_rate
        + cached_tokens * cached_rate
        + completion_tokens * output_rate
    )
    return total / 1_000_000.0


def cost_usd(usage: TokenUsage, pricing: dict) -> Optional[float]:
    """Actual billed USD for one call, or None when the model has no configured rate.

    Subscription-authenticated Claude Code CLI calls (``billing_mode ==
    'subscription_included'`` or ``backend == 'cli'``) incur $0.00 incremental
    API billing; their API-equivalent token estimate is tracked separately so
    client-side estimates are never reported as money charged to the account.
    """
    if usage.billing_mode == "subscription_included" or usage.backend == "cli":
        return 0.0
    return _raw_rate_cost_usd(usage, pricing)


_USAGE_WRITE_LOCK = threading.Lock()


def record_usage(output_dir: Optional[str], usage: TokenUsage) -> None:
    """Append one usage record to the run's ``token_usage.jsonl``.

    Best-effort by contract: metering never raises into the caller.
    Thread-safe for concurrent V7 agents (e.g. Stage 4 Parallel Critic).
    """
    if not output_dir:
        return
    try:
        path = os.path.join(output_dir, USAGE_FILENAME)
        line = json.dumps(usage.to_dict(), allow_nan=False) + "\n"
        with _USAGE_WRITE_LOCK:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass


def record_response_usage(
    output_dir: Optional[str],
    response: Any,
    *,
    agent: str,
    model: str,
    provider: str,
    stage: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Optional[TokenUsage]:
    """Extract one provider response's usage, stamp it, and write one row.

    Shared by the in-run call sites that do not go through
    BaseAgent.call_llm (the review gate's revision call and the literature /
    citation judges), so every billed call of a run reaches
    token_usage.jsonl and can be priced by the per-run guard (Phase 1j T3).
    Returns the TokenUsage, or None when there is nothing to write. Metering
    stays best-effort: it never raises into the caller.
    """
    if not output_dir:
        return None
    try:
        usage = extract_usage(response, agent, model, provider)
        usage.timestamp = timestamp or datetime.utcnow().isoformat()
        usage.stage = stage
        record_usage(output_dir, usage)
        return usage
    except Exception:  # noqa: BLE001 — metering is never fatal
        return None


def load_usage(output_dir: str) -> list[TokenUsage]:
    """Read back every recorded call for a run."""
    path = os.path.join(output_dir, USAGE_FILENAME)
    out: list[TokenUsage] = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            d.pop("total_tokens", None)
            try:
                out.append(TokenUsage(**d))
            except TypeError:
                continue
    return out


def load_usage_from_checkpoint(output_dir: str) -> list[TokenUsage]:
    """Rebuild usage from ``checkpoint.json``'s in-memory log.

    ``_meter`` deliberately writes each call to TWO places: the run's
    ``token_usage.jsonl`` and ``ctx.log``, which is re-serialized into
    the checkpoint at every stage boundary. That redundancy is what
    makes the accounting survivable — the jsonl is an append-only file
    on disk that a stray command, a crash mid-write, or a resumed run
    can truncate, while the checkpoint is rewritten whole from memory.
    (It earned its keep on 2026-08-08, when a mistaken ``rm`` removed a
    live run's usage file and every row came back from the checkpoint.)
    """
    path = os.path.join(output_dir, "checkpoint.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            ck = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return []
    out: list[TokenUsage] = []
    for e in ck.get("log") or []:
        if "prompt_tokens" not in e:
            continue
        out.append(
            TokenUsage(
                agent=e.get("agent", "?"),
                model=e.get("model", "?"),
                provider=str(e.get("provider") or ""),
                prompt_tokens=int(e.get("prompt_tokens") or 0),
                completion_tokens=int(e.get("completion_tokens") or 0),
                cached_prompt_tokens=int(e.get("cached_prompt_tokens") or 0),
                timestamp=e.get("timestamp"),
                cache_creation_tokens=int(e.get("cache_creation_tokens") or 0),
                backend=e.get("backend"),
                billing_mode=e.get("billing_mode"),
                estimated_api_equivalent_cost_usd=e.get("estimated_api_equivalent_cost_usd"),
            )
        )
    return out


def load_usage_from_lsar(output_dir: str) -> list[TokenUsage]:
    """Read the reviewer's own token records for this run.

    Audit issue 11: LSAR already measures every call it makes and writes
    lsar_review/cycle_<n>/token_usage.json (one list of rows with provider /
    model / stage / prompt_tokens / completion_tokens / cached_prompt_tokens).
    EDM-ARS read only token_usage.jsonl at the run root, so up to three LSAR
    reviews per cycle -- the single largest per-paper cost after the Writer --
    never reached run_cost.json and could not trip cost_budget_usd.

    Rows come back as TokenUsage with agent="lsar:<stage>", so a reader can
    see which stage the reviewer's own money went on.
    """
    out: list[TokenUsage] = []
    review_root = os.path.join(output_dir, "lsar_review")
    if not os.path.isdir(review_root):
        return out
    for name in sorted(os.listdir(review_root)):
        path = os.path.join(review_root, name, "token_usage.json")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                raw_payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        rows = (
            raw_payload.get("calls")
            if isinstance(raw_payload, dict) and isinstance(raw_payload.get("calls"), list)
            else raw_payload
        )
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            stage = str(row.get("stage") or "review")
            out.append(
                TokenUsage(
                    agent="lsar:" + stage,
                    model=str(row.get("actual_model") or row.get("model") or "?"),
                    provider=str(row.get("provider") or ""),
                    prompt_tokens=int(
                        row.get("prompt_tokens")
                        if row.get("prompt_tokens") is not None
                        else (row.get("input_tokens") or 0)
                    ),
                    completion_tokens=int(
                        row.get("completion_tokens")
                        if row.get("completion_tokens") is not None
                        else (row.get("output_tokens") or 0)
                    ),
                    cached_prompt_tokens=int(
                        row.get("cached_prompt_tokens")
                        if row.get("cached_prompt_tokens") is not None
                        else (row.get("cache_read_input_tokens") or 0)
                    ),
                    cache_creation_tokens=int(
                        row.get("cache_creation_input_tokens")
                        or row.get("cache_creation_tokens")
                        or 0
                    ),
                    billing_mode=row.get("billing_mode"),
                    estimated_api_equivalent_cost_usd=row.get(
                        "estimated_api_equivalent_cost_usd"
                    ),
                )
            )
    return out


def load_usage_best(output_dir: str) -> list[TokenUsage]:
    """Whichever record of this run is more complete, plus the reviewer's own.

    Costing must not silently under-report because one of the two sinks lost
    rows: an undercount reads exactly like a cheap run. LSAR rows are additive
    -- they cannot be in the checkpoint, because the reviewer writes them
    itself.
    """
    jsonl = load_usage(output_dir)
    ckpt = load_usage_from_checkpoint(output_dir)
    base = ckpt if len(ckpt) > len(jsonl) else jsonl
    return list(base) + load_usage_from_lsar(output_dir)


@dataclass
class CostSummary:
    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Optional[float] = None
    #: Calls whose model had no configured rate. A non-empty list means
    #: cost_usd covers only PART of the run and must be reported as a
    #: lower bound.
    unpriced_models: list = field(default_factory=list)
    by_agent: dict = field(default_factory=dict)
    by_model: dict = field(default_factory=dict)
    #: Phase 1j WP1: priced calls split by the rate period they ran in
    #: ("peak", "offpeak", "unknown" = no timestamp, priced at peak; "flat" =
    #: a model with no time-of-day rate).
    by_period: dict = field(default_factory=dict)
    cache_creation_tokens: int = 0
    subscription_cli_calls: int = 0
    estimated_api_equivalent_cost_usd: float = 0.0


def summarize(usages: list[TokenUsage], pricing: dict) -> CostSummary:
    """Aggregate a run's calls into totals, by agent and by model."""
    s = CostSummary(n_calls=len(usages))
    priced_total = 0.0
    est_equiv_total = 0.0
    any_priced = False
    unpriced: set[str] = set()
    total_tokens_acc = 0
    for u in usages:
        s.prompt_tokens += u.prompt_tokens
        s.completion_tokens += u.completion_tokens
        s.cached_prompt_tokens += u.cached_prompt_tokens
        s.cache_creation_tokens += u.cache_creation_tokens
        total_tokens_acc += u.total_tokens
        is_sub_cli = u.billing_mode == "subscription_included" or u.backend == "cli"
        if is_sub_cli:
            s.subscription_cli_calls += 1
            raw_est = (
                u.estimated_api_equivalent_cost_usd
                if u.estimated_api_equivalent_cost_usd is not None
                else (_raw_rate_cost_usd(u, pricing) or 0.0)
            )
            est_equiv_total += float(raw_est)
        c = cost_usd(u, pricing)
        if c is None:
            unpriced.add(u.model)
        else:
            any_priced = True
            priced_total += c
            if not is_sub_cli:
                est_equiv_total += c
            bucket = s.by_period.setdefault(call_period(u, pricing), {"n_calls": 0, "cost_usd": 0.0})
            bucket["n_calls"] += 1
            bucket["cost_usd"] += c
        agent = s.by_agent.setdefault(
            u.agent, {"n_calls": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "cost_usd": 0.0}
        )
        agent["n_calls"] += 1
        agent["prompt_tokens"] += u.prompt_tokens
        agent["completion_tokens"] += u.completion_tokens
        agent["cost_usd"] += c or 0.0
        model = s.by_model.setdefault(
            u.model, {"n_calls": 0, "total_tokens": 0, "cost_usd": 0.0}
        )
        model["n_calls"] += 1
        model["total_tokens"] += u.total_tokens
        model["cost_usd"] += c or 0.0
    s.total_tokens = total_tokens_acc
    s.cost_usd = round(priced_total, 6) if any_priced else None
    s.estimated_api_equivalent_cost_usd = round(est_equiv_total, 6)
    s.unpriced_models = sorted(unpriced)
    return s


def write_summary(output_dir: str, config: dict) -> Optional[dict]:
    """Aggregate the run and write ``run_cost.json``. Returns the dict."""
    usages = load_usage_best(output_dir)
    if not usages:
        return None
    pricing = load_pricing(config)
    summary = summarize(usages, pricing)
    payload = asdict(summary)
    payload["pricing_source"] = (
        (getattr(pricing, "source", "") or "config.yaml pricing.per_million_tokens")
        if pricing
        else "NOT CONFIGURED"
    )
    payload["peak_rules"] = (
        "each call priced at the rate of the hour it ran (config.yaml pricing.peak)"
        if getattr(pricing, "peak", None) is not None
        else "none configured: flat rates"
    )
    payload["note"] = (
        "Token counts are MEASURED from provider usage reports. Cost (cost_usd) "
        "reflects paid API billing only (subscription-included Claude CLI calls "
        "record cost_usd=0.0 and report API-equivalent estimates separately in "
        "estimated_api_equivalent_cost_usd)."
    )
    try:
        with open(
            os.path.join(output_dir, SUMMARY_FILENAME), "w", encoding="utf-8"
        ) as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
    except OSError:
        pass
    return payload
