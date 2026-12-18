"""Phase 1e section 5.3: citation fidelity judge.

Every sentence that cites a work is checked against that work's abstract by a
DeepSeek judge at temperature 0:

* supported - the abstract states or directly implies what the sentence
  attributes to the work;
* partly_supported - the direction is consistent but the abstract does not
  support at least one specific claim (population, magnitude, mechanism);
* unsupported - the abstract does not support the claim, or contradicts it.

An unsupported sentence is rewritten through the gate track's rewrite contract
(src/rewrite_contract.py, PHASE1E_INSTRUCTIONS section 2.4) and re-judged; when
that is unavailable or the rewrite is rejected, the citation is dropped
deterministically from that sentence and the bibliography entry is removed
when the key is no longer cited. A sentence whose work has no abstract in the
run artifacts is recorded as not judged - the judge never guesses.

Every judgment is written to citation_fidelity.json in the run directory.
run_citation_fidelity(run_dir, results, config, llm) is the finalize entry
point; the gate track adds the call (see docs/PHASE1E_INTERFACES.md). The
function never fabricates a verdict: with no judge it records
status="judge_unavailable" and changes nothing.

Phase 1j Part 3 (owner-approved 2026-11-07) makes the release path read this
report: an unparsable or failed answer gets one retry with the same prompt and
cap, then stays not_judged; not_judged counts are exposed (no-abstract
citations apart), more than 10% unjudged blocks release, a report with no judge
blocks release, and a citation marked for dropping whose drop could not be
applied counts as remaining and blocks release. A parsed unsupported label
stays advisory until its false-positive rate is measured (plan section 3).

Round two (owner-approved 2026-11-07) closes the crash path: a missing,
unreadable or unparseable report, or one whose status says the check was
skipped, blocks release too, with the existing judge_unavailable code -- the
condition is that the citation check did not run.

Batch 48.1 (2026-11-20, decided under the owner's standing order of
2026-11-16; class B: what the judge is shown): the judge reads each
\\val{key} as the value the paper prints (the run's numbers.tex), never the
key's name; a key numbers.tex does not define reads "[a number]". The
report's sentence is what the judge read, so labels on sentences with run
values are not comparable across this batch.

Batch 48.2 (2026-11-20, the same order; class B: a rule on what is deleted):
in this step only, a running-prose sentence under the top-level Method heading
whose citations of an unsupported key are all parenthetical keeps its words and
loses the key (citation_removals[...]["trimmed_method_sentence"]); a caption,
table cell or footnote, and a trim WP2 would not accept as a rewrite, follow
WP2 as before (src/citations.py remove_citations_by_sentence).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from src import citations
from src.citations import (
    _count_citations,
    _normalized_sentence,
    _rewrite_cite_commands,
    citation_occurrences,
    remove_bib_entries,
    remove_citations_by_sentence,
    section_at,
)

SUPPORTED = "supported"
PARTLY_SUPPORTED = "partly_supported"
UNSUPPORTED = "unsupported"
NOT_JUDGED = "not_judged"

VALID_LABELS: tuple[str, ...] = (SUPPORTED, PARTLY_SUPPORTED, UNSUPPORTED)

#: Report file written into the run directory.
REPORT_NAME = "citation_fidelity.json"

#: Files the run writes that carry cited-work metadata (title/abstract).
ABSTRACT_SOURCES: tuple[str, ...] = (
    "literature_context.json",
    "literature_context_expanded.json",
    "retrieved_literature.json",
    "literature_filter.json",
)

#: Judge prompt: one cited work + one sentence. Wording is part of the
#: evidence trail; the labels are the three labels of PHASE1E_INSTRUCTIONS
#: section 5.3 and nothing else is accepted.
JUDGE_PROMPT = """You are a citation-fidelity judge for a research manuscript.

Decide whether the CITED WORK (its title and abstract) supports the SENTENCE
as written. Judge only the claim the sentence makes; do not judge writing
style, and do not use outside knowledge beyond the abstract.

CITED WORK
Title: {title}
Authors: {authors}
Year: {year}
Venue: {venue}
DOI: {doi}
Abstract: {abstract}

SENTENCE
{sentence}

Label rules:
- supported: the abstract states or directly implies the claim(s) the
  sentence attributes to this work, including its population and direction.
- partly_supported: the direction is consistent, but the abstract does not
  support at least one specific claim (population, magnitude, mechanism or
  scope) that the sentence attributes to it.
- unsupported: the abstract does not support the claim, states something
  different, or contradicts it.

Return ONLY a JSON object:
{{"label": "supported" | "partly_supported" | "unsupported", "reason": "<at most 30 words>"}}
"""

Judge = Callable[[str], str]


@dataclass
class CitationJudge:
    """A judge callable carrying the provider/model for the report."""

    call: Judge
    provider: str = ""
    model: str = ""

    def __call__(self, prompt: str) -> str:
        return self.call(prompt)


# ---------------------------------------------------------------------------
# Judge construction (config-driven, cheap model, temperature 0)
# ---------------------------------------------------------------------------


def _config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config.yaml"


def load_pipeline_config() -> dict[str, Any]:
    """Best-effort load of the repo config; empty dict if unavailable."""
    try:
        import yaml

        path = _config_path()
        if not path.exists():
            return {}
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - a missing config is not a crash
        return {}


def network_defaults_enabled() -> bool:
    """Whether the default network paths may run (off inside pytest)."""
    if os.environ.get("EDMARS_CITATION_FIDELITY", "").strip().lower() in {
        "0",
        "off",
        "false",
        "no",
        "disabled",
    }:
        return False
    if os.environ.get("EDMARS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return True


def _provider_api_key(provider: str) -> str:
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    env_name = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "minimax": "MINIMAX_API_KEY",
    }.get(provider, "ANTHROPIC_API_KEY")
    return os.environ.get(env_name, "").strip()


def _judge_model_and_provider(config: Optional[Mapping[str, Any]]) -> tuple[str, str, Optional[str]]:
    """Resolve the cheap judge model from config.yaml.

    Precedence: literature.citation_fidelity.model / provider, then the
    provider resolver for the problem_formulator stage (the same stage the
    literature relevance judge uses), then the config llm_provider default.
    """
    cfg: Mapping[str, Any] = config if config is not None else load_pipeline_config()
    lit = cfg.get("literature") or {}
    fidelity = lit.get("citation_fidelity") if isinstance(lit, Mapping) else None
    if isinstance(fidelity, Mapping):
        model = str(fidelity.get("model") or "").strip()
        provider = str(fidelity.get("provider") or "").strip()
        if model:
            return model, provider or str(cfg.get("llm_provider") or "deepseek"), None
    try:
        from src.agents.provider_resolver import resolve_provider_for_stage

        resolved = resolve_provider_for_stage("problem_formulator", dict(cfg))
        return resolved.model, resolved.name, resolved.base_url
    except Exception:  # noqa: BLE001 - bad config means no judge, not a crash
        model = "deepseek-flash"
        provider = str(cfg.get("llm_provider") or "deepseek")
        return model, provider, None


def make_citation_judge(
    config: Optional[Mapping[str, Any]] = None,
    *,
    output_dir: Optional[str] = None,
    run_guard: Any = None,
    stage: str = "VERIFYING",
    agent: str = "citation_fidelity_judge",
) -> Optional[CitationJudge]:
    """Build the configured DeepSeek judge, or None when unavailable.

    Temperature is 0 and max_tokens is small (a label and a short reason): the
    judge is deliberately cheap, per PHASE1E_INSTRUCTIONS section 5.3.

    Phase 1j T3: when built for a live run, output_dir makes every judged
    call write one row to the run's token_usage.jsonl and run_guard checks
    the per-run limits before the call and counts it after. This call path
    runs inside finalize/VERIFYING and used to bill with no row in the run's
    ledger.
    """
    if not network_defaults_enabled():
        return None
    cfg: Mapping[str, Any] = config if config is not None else load_pipeline_config()
    model, provider, base_url = _judge_model_and_provider(cfg)
    from src.claude_cli_backend import resolve_claude_backend

    use_claude_cli = provider == "anthropic" and resolve_claude_backend(cfg) == "cli"
    api_key = _provider_api_key(provider)
    if not api_key and not use_claude_cli:
        return None

    def _before_call() -> None:
        if run_guard is not None:
            run_guard.before_call(stage=stage, agent=agent)

    def _meter(response: Any) -> None:
        if not output_dir:
            return
        from src.cost import record_response_usage

        usage = record_response_usage(
            str(output_dir),
            response,
            agent=agent,
            model=model,
            provider=provider,
            stage=stage,
        )
        if run_guard is not None and usage is not None:
            run_guard.observe(usage)

    try:
        if provider in ("deepseek", "openai", "gemini"):
            import openai  # type: ignore[import-not-found]

            provider_block = dict(cfg.get(provider) or {})
            client_kwargs: dict[str, Any] = {"api_key": api_key}
            resolved_base = base_url or provider_block.get("base_url")
            if not resolved_base and provider == "gemini":
                resolved_base = os.environ.get(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai/",
                )
            if resolved_base:
                client_kwargs["base_url"] = resolved_base
            client = openai.OpenAI(**client_kwargs)

            def _call(prompt: str) -> str:
                _before_call()
                req_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 300,
                }
                if provider == "deepseek":
                    # Phase 1j Part 3: disable DeepSeek's default thinking mode.
                    req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                response = client.chat.completions.create(**req_kwargs)
                _meter(response)
                return response.choices[0].message.content or ""

            return CitationJudge(_call, provider=provider, model=model)
        if use_claude_cli:
            from src.claude_cli_backend import call_claude_detailed
            from src.cost import TokenUsage, record_usage

            def _call_anthropic_cli(prompt: str) -> str:
                _before_call()
                cli_res = call_claude_detailed(
                    prompt=prompt,
                    model=model,
                    backend="cli",
                    config=cfg,
                    effort="low",
                    max_tokens=600,
                    unsupported_param_policy="warn",
                )
                if output_dir:
                    meta = cli_res.metadata
                    usage = TokenUsage(
                        agent=agent,
                        model=meta.actual_model or model,
                        provider=provider,
                        prompt_tokens=meta.total_prompt_tokens,
                        completion_tokens=meta.output_tokens,
                        cached_prompt_tokens=meta.cache_read_input_tokens,
                        cache_creation_tokens=meta.cache_creation_input_tokens,
                        stage=stage,
                        timestamp=meta.timestamp,
                        backend="cli",
                        billing_mode="subscription_included",
                        estimated_api_equivalent_cost_usd=meta.estimated_api_equivalent_cost_usd,
                        request_id=meta.request_id,
                        claude_code_version=meta.claude_code_version,
                    )
                    record_usage(str(output_dir), usage)
                    if run_guard is not None:
                        run_guard.observe(usage)
                return cli_res.text

            return CitationJudge(_call_anthropic_cli, provider=provider, model=model)
        if provider in ("anthropic", "minimax"):
            import anthropic  # type: ignore[import-not-found]
            from src.agents.base import should_omit_temperature

            client_kwargs = {"api_key": api_key}
            if provider == "minimax":
                minimax_block = dict(cfg.get("minimax") or {})
                client_kwargs["base_url"] = base_url or minimax_block.get(
                    "base_url", "https://api.minimax.io/anthropic"
                )
            elif base_url:
                client_kwargs["base_url"] = base_url
            client = anthropic.Anthropic(**client_kwargs)
            omit_temp = should_omit_temperature(model, provider=provider)
            is_haiku5 = "haiku-5" in str(model or "").lower()

            def _call_anthropic(prompt: str) -> str:
                _before_call()
                req_kwargs: dict[str, Any] = {
                    "model": model,
                    "max_tokens": 600 if omit_temp else 300,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if not omit_temp:
                    req_kwargs["temperature"] = 0
                elif provider == "anthropic":
                    req_kwargs["output_config"] = {"effort": "low"}
                    if is_haiku5:
                        req_kwargs["thinking"] = {"type": "disabled"}
                response = client.messages.create(**req_kwargs)
                _meter(response)
                blocks = [
                    getattr(block, "text", "")
                    for block in getattr(response, "content", [])
                    if getattr(block, "type", "text") == "text"
                ]
                return "".join(block for block in blocks if isinstance(block, str))

            return CitationJudge(_call_anthropic, provider=provider, model=model)
    except Exception:  # noqa: BLE001 - SDK missing/import failure means no judge
        return None
    return None


# ---------------------------------------------------------------------------
# Cited-work abstracts
# ---------------------------------------------------------------------------


def title_key(title: str) -> str:
    """Normalized title used to join a citation key to a cited-work record."""
    return "title:" + " ".join(re.findall(r"[a-z0-9]+", str(title or "").lower()))


def _normalize_key(raw: Any) -> str:
    try:
        return citations.sanitize_key(str(raw or ""))
    except Exception:  # noqa: BLE001 - sanitize_key is pure; this is defensive
        return re.sub(r"[^a-z0-9]+", "", str(raw or "").lower())


def _index_record(record: Mapping[str, Any], index: dict[str, dict[str, Any]]) -> None:
    """Index one cited-work record by citation key and by normalized title."""
    title = str(record.get("title") or "").strip()
    abstract = str(record.get("abstract") or "").strip()
    if not title:
        return
    entry = {
        "key": _normalize_key(record.get("paperId") or record.get("id") or ""),
        "title": title,
        "authors": record.get("authors") or [],
        "year": record.get("year"),
        "venue": str(record.get("venue") or ""),
        "doi": str(record.get("doi") or ""),
        "abstract": abstract,
    }
    key = entry["key"]
    if key:
        existing = index.get(key)
        if existing is None or (not existing.get("abstract") and abstract):
            index[key] = entry
    key_by_title = title_key(title)
    existing = index.get(key_by_title)
    if existing is None or (not existing.get("abstract") and abstract):
        index[key_by_title] = entry


def load_abstract_index(
    run_dir: str | os.PathLike[str],
    *,
    extra_records: Optional[Iterable[Mapping[str, Any]]] = None,
) -> dict[str, dict[str, Any]]:
    """Build an index of cited works from the run's own artifacts.

    Reads the literature-context JSON files the run wrote (title, abstract,
    authors, year, venue, doi) and merges in any extra records the caller has
    (finalize can pass the Writer's pool). Seeds from
    data_registry/literature_seeds.yaml are merged too: the seed records carry
    the API abstract when Crossref/OpenAlex supplied one.
    """
    index: dict[str, dict[str, Any]] = {}
    root = Path(run_dir)
    for name in ABSTRACT_SOURCES:
        path = root / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, Mapping):
            papers = data.get("papers") or data.get("kept") or []
        elif isinstance(data, list):
            papers = data
        else:
            papers = []
        for record in papers or []:
            if isinstance(record, Mapping):
                _index_record(record, index)
    try:
        from src.literature_seeds import iter_canon_works, load_seeds

        for _topic, work in iter_canon_works(load_seeds()):
            _index_record(work, index)
    except (OSError, ValueError, ImportError):
        pass
    for record in extra_records or []:
        if isinstance(record, Mapping):
            _index_record(record, index)
    return index


def lookup_work(index: Mapping[str, dict[str, Any]], key: str) -> Optional[dict[str, Any]]:
    """Find the cited work for a citation key (key first, then sanitized key)."""
    for candidate in (str(key), _normalize_key(key), _normalize_key("seed_" + str(key))):
        record = index.get(candidate)
        if record is not None:
            return dict(record)
    return None


# ---------------------------------------------------------------------------
# Prompt, response parsing, sentence collection
# ---------------------------------------------------------------------------


def build_judge_prompt(sentence: str, work: Mapping[str, Any]) -> str:
    """One judge prompt. Exposed for tests and for the audit trail."""
    authors = work.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    return JUDGE_PROMPT.format(
        title=str(work.get("title") or ""),
        authors="; ".join(str(author) for author in authors) or "(not supplied)",
        year=work.get("year") or "(not supplied)",
        venue=str(work.get("venue") or "(not supplied)"),
        doi=str(work.get("doi") or "(not supplied)"),
        abstract=str(work.get("abstract") or "")[:2400],
        sentence=sentence.strip(),
    )


def parse_judge_response(text: str) -> tuple[Optional[str], str]:
    """Parse the judge JSON. Returns (label or None, reason)."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty judge response"
    candidate = text.strip()
    candidate = re.sub(r"^\s*" + chr(96) * 3 + r"(?:json)?\s*", "", candidate)
    candidate = re.sub(r"\s*" + chr(96) * 3 + r"\s*$", "", candidate)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        return None, "no JSON object in judge response"
    try:
        payload = json.loads(candidate[start : end + 1])
    except ValueError as exc:
        return None, "invalid JSON: " + str(exc)
    if not isinstance(payload, Mapping):
        return None, "judge response is not a JSON object"
    raw = str(payload.get("label") or payload.get("verdict") or "").strip().lower()
    normalized = raw.replace("-", "_").replace(" ", "_")
    label = None
    if normalized in VALID_LABELS:
        label = normalized
    elif normalized in {"partly", "partially_supported", "partial"}:
        label = PARTLY_SUPPORTED
    elif normalized in {"not_supported", "unsupported_by_abstract", "contradicted"}:
        label = UNSUPPORTED
    elif normalized in {"support", "supported_by_abstract", "yes"}:
        label = SUPPORTED
    reason = re.sub(r"\s+", " ", str(payload.get("reason") or "")).strip()[:300]
    return label, reason


def collect_citing_sentences(tex: str) -> list[dict[str, Any]]:
    """One entry per sentence that cites at least one work, in source order."""
    grouped: dict[tuple[int, int], dict[str, Any]] = {}
    for occurrence in citation_occurrences(tex):
        span = (occurrence["sentence_start"], occurrence["sentence_end"])
        entry = grouped.get(span)
        if entry is None:
            entry = {
                "sentence_start": span[0],
                "sentence_end": span[1],
                "keys": [],
            }
            grouped[span] = entry
        for key in occurrence["keys"]:
            if key and key != "*" and key not in entry["keys"]:
                entry["keys"].append(key)
    return [grouped[span] for span in sorted(grouped)]


def _sentence_text(tex: str, span: Mapping[str, Any]) -> str:
    return tex[int(span["sentence_start"]) : int(span["sentence_end"])]


#: Batch 48.1 (2026-11-20): what the judge reads for a \val{key} whose key the
#: run's numbers.tex does not define, or when the run has no numbers.tex. It is
#: never the key's name.
UNKNOWN_VALUE_TEXT = "[a number]"

#: A \val{key} macro (numbers.tex defines \val with one argument).
_VAL_MACRO_RE = re.compile(r"\\val\s*\{([^{}]*)\}")


def printed_value_text(rendered: Any) -> str:
    """A value numbers.tex prints, as a reader of the paper sees it (batch 48.1).

    The forms numbers.tex writes: plain digits, a thousands separator "{,}"
    ("12{,}082"), a minus "\\ensuremath{-}", a percent sign "\\%", and the word
    "none". They read "12,082", "\u22123", "10.39%" and "none"; every other
    character is kept as printed.
    """
    text = str(rendered if rendered is not None else "").strip()
    return (
        text.replace("{,}", ",")
        .replace("\\ensuremath{-}", "\u2212")
        .replace("\\%", "%")
    )


def printed_values(run_dir: str | os.PathLike[str]) -> dict[str, str]:
    """The run's numbers.tex as key -> printed value (raw TeX); {} when absent.

    Batch 48.1: finalize step (a) writes numbers.tex before step (b4) runs the
    judge, so the values the paper prints are on disk when it reads them.
    """
    path = Path(run_dir) / "numbers.tex"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):  # missing or unreadable: every value is "[a number]"
        return {}
    from src.released_facts import numbers_tex_entries

    return {
        str(key): str(entry.get("rendered") or "")
        for key, entry in numbers_tex_entries(text).items()
    }


def _strip_tex(sentence: str, printed: Optional[Mapping[str, str]] = None) -> str:
    """Readable sentence text for the judge: citation commands become [CIT].

    Batch 48.1 (2026-11-20): each \\val{key} becomes the value the paper prints
    for the key, as a reader sees it (``printed`` maps a key to its numbers.tex
    value; printed_value_text renders it). A key not in ``printed``, and every
    key when no map is given, becomes "[a number]". The value is put in before
    the rule that replaces a command by its argument, so the judge reads
    "a sample of 12,082 White and ethnically minoritized tenth graders" where it
    read the key's name (round 110's prediction run).
    """
    values = printed or {}
    cleaned = re.sub(
        r"\\(?:cite|citep|citet|parencite|textcite|autocite|citeauthor|citeyear|citealp|citealt|nocite)\*?(?:\[[^\]]*\])*\{[^{}]*\}",
        "[CITATION]",
        sentence,
    )

    def _value(match: re.Match[str]) -> str:
        key = match.group(1).replace("\\_", "_").strip()
        if key in values:
            return printed_value_text(values[key])
        return UNKNOWN_VALUE_TEXT

    cleaned = _VAL_MACRO_RE.sub(_value, cleaned)
    cleaned = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", cleaned)
    cleaned = cleaned.replace("$", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Deterministic citation drop
# ---------------------------------------------------------------------------


def drop_citation_key(tex: str, start: int, end: int, key: str) -> tuple[str, int]:
    """Remove one citation key from the commands inside one sentence span.

    Only this span is touched: the same key cited in another sentence keeps
    its citation. Returns (new_tex, number_of_occurrences_removed).
    """
    if start < 0 or end > len(tex) or start >= end:
        return tex, 0
    segment = tex[start:end]
    new_segment, removed = _rewrite_cite_commands(segment, {key})
    if not removed:
        return tex, 0
    return tex[:start] + new_segment + tex[end:], removed


# ---------------------------------------------------------------------------
# The finalize entry point
# ---------------------------------------------------------------------------


def _judge_descriptor(judge: Optional[Any], injected: bool = False) -> dict[str, Any]:
    if judge is None:
        return {"mode": "unavailable", "provider": None, "model": None}
    return {
        "mode": "injected" if injected else "llm",
        "provider": str(getattr(judge, "provider", "") or ""),
        "model": str(getattr(judge, "model", "") or ""),
    }


def _contract_rewrite(
    original: str,
    llm: Judge,
) -> Optional[str]:
    """Rewrite one sentence through the gate track's rewrite contract.

    Imported lazily: the contract belongs to the gate track and may not be
    merged yet. Any absence or rejection returns None, and the caller drops the
    citation instead (PHASE1E_INSTRUCTIONS section 5.3 allows either action).
    """
    try:
        from src.rewrite_contract import rewrite_with_contract
    except Exception:  # noqa: BLE001 - contract not merged yet
        return None
    try:
        result = rewrite_with_contract(
            original,
            llm_call=llm,
            judge_call=llm,
        )
    except Exception:  # noqa: BLE001 - a failed rewrite never costs the run
        return None
    if not isinstance(result, Mapping) or not result.get("accepted"):
        return None
    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    return text.strip()


def _write_report(run_dir: Path, report: dict[str, Any]) -> None:
    path = run_dir / REPORT_NAME
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _summary(judgments: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "supported": 0,
        "partly_supported": 0,
        "unsupported": 0,
        "not_judged": 0,
        "judge_error": 0,
        "rewritten": 0,
        "citation_dropped": 0,
    }
    for judgment in judgments:
        label = str(judgment.get("label") or "")
        if label in summary:
            summary[label] += 1
        action = str(judgment.get("action") or "")
        if action == "rewritten":
            summary["rewritten"] += 1
        elif action == "citation_dropped":
            summary["citation_dropped"] += 1
    return summary


#: Phase 1j Part 3 (owner-approved 2026-11-07): a paper may not be released
#: when more than this share of its judged citation calls came back unparsable
#: or failed. Strictly greater than the limit blocks; the no-abstract citations
#: are not judge calls and are left out of the denominator.
MAX_UNJUDGED_SHARE = 0.10

#: Internal: a judgment whose judge call was attempted but produced no label.
UNJUDGED = "unjudged"


def citation_report_metrics(report: Mapping[str, Any]) -> dict[str, Any]:
    """The counts the release rules read, from a new or a recorded 1i report.

    New reports record the counts; a recorded 1i report predates them, so the
    same numbers are derived from its judgments and reasons (exactly how WP-T
    T5 counted: judge calls = judgments minus the no-abstract ones; unparsable =
    reason starts 'unparsable judge response:'; failed = reason starts
    'judge call failed:'). The no-abstract citations are kept apart and are
    never in the denominator.
    """
    judgments = [j for j in (report.get("judgments") or []) if isinstance(j, Mapping)]
    reasons = [str(j.get("reason") or "") for j in judgments]
    n_abstract_missing = int(report.get("n_abstract_missing") or 0)
    n_unparsable = report.get("n_unparsable")
    if n_unparsable is None:
        n_unparsable = sum(
            1 for reason in reasons if reason.startswith("unparsable judge response:")
        )
    n_call_failed = report.get("n_call_failed")
    if n_call_failed is None:
        n_call_failed = sum(
            1 for reason in reasons if reason.startswith("judge call failed:")
        )
    n_unparsable = int(n_unparsable or 0)
    n_call_failed = int(n_call_failed or 0)
    reported_judged = report.get("n_judged_calls")
    if reported_judged is not None:
        n_judged_calls = max(0, int(reported_judged))
    else:
        n_judged_calls = max(0, len(judgments) - n_abstract_missing)
    reported_unjudged = report.get("n_unjudged")
    n_unjudged = (
        int(reported_unjudged or 0)
        if reported_unjudged is not None
        else n_unparsable + n_call_failed
    )
    n_judged_calls = max(n_judged_calls, n_unjudged)
    n_drop_not_applied = report.get("n_drop_not_applied")
    if n_drop_not_applied is None:
        legacy_drop_failure = str(report.get("reason") or "").startswith(
            "citation drop could not be applied"
        )
        n_drop_not_applied = (
            sum(
                1 for j in judgments
                if str(j.get("action") or "") == "citation_dropped"
            )
            if legacy_drop_failure else 0
        )
    n_drop_not_applied = int(n_drop_not_applied or 0)
    n_parsed = max(0, n_judged_calls - n_unjudged)
    return {
        "n_judgments": len(judgments),
        "n_judged_calls": n_judged_calls,
        "n_unparsable": n_unparsable,
        "n_call_failed": n_call_failed,
        "n_unjudged": n_unjudged,
        "n_abstract_missing": n_abstract_missing,
        "n_parsed": n_parsed,
        "parse_rate": (n_parsed / n_judged_calls) if n_judged_calls else None,
        "unjudged_share": (n_unjudged / n_judged_calls) if n_judged_calls else None,
        "n_unsupported_remaining": int(report.get("unsupported_remaining") or 0),
        "n_drop_not_applied": n_drop_not_applied,
        "drop_not_applied": [
            str(key) for key in (report.get("drop_not_applied") or [])
        ],
    }


def _judge_label_with_retry(
    judge: Callable[[str], str], prompt: str,
) -> tuple[Optional[str], str, int, Optional[str]]:
    """One retry with the same prompt (and so the same cap) on failure.

    Phase 1j Part 3: an unparsable answer or a failed call gets exactly one
    retry. Returns (label, reason, attempts, error); a label of None means both
    attempts failed and the error describes the last one.
    """
    attempts = 0
    last_error: Optional[str] = None
    for attempt in (1, 2):
        attempts = attempt
        try:
            response = judge(prompt)
        except Exception as exc:  # noqa: BLE001 - recorded, then one retry
            last_error = "judge call failed: " + type(exc).__name__
            continue
        label, reason = parse_judge_response(response)
        if label is not None:
            return label, reason, attempts, None
        last_error = "unparsable judge response: " + reason
    return None, "", attempts, last_error


#: Batch 48.2 (2026-11-20): the top-level heading under which an unsupported
#: parenthetical citation leaves its sentence and the sentence keeps its words.
#: Every paper of the 1j rounds with the step before this one recorded has one
#: method heading at the top level, and it is "Method".
METHOD_SECTION = "Method"


def apply_citation_drops(
    tex: str, drop_sentences: list[tuple[str, str]]
) -> tuple[
    str, list[dict[str, Any]], list[str], list[dict[str, Any]],
    list[tuple[str, str]],
]:
    """Apply WP2's sentence rule to every key marked in one sentence at once.

    Round eight (2026-11-09, N9 Part 4 item 1). Before this the finalize loop
    dropped one key at a time; an earlier drop in the same sentence changed the
    sentence's normalized text, so every later key of that sentence found no
    span and was counted as a failed drop (round 1: 19 keys in 7 cells, each
    caused by an earlier parenthetical trim or whole-sentence deletion).

    The pairs come from the judge loop in sentence order. All pairs whose
    sentence text is identical are applied in one remove_citations_by_sentence
    call: a parenthetical list loses all its bad keys together, a sentence
    needing deletion is deleted whole, and a key is reported dropped only when
    its own citations left the group's spans - never because another key of its
    group left.

    Round nine (2026-11-09, N10 Part 2): the count is per pair, not per key, and
    the function also returns the failed (sentence, key) pairs. A pair fails
    when the sentence occurrence is not found, or when the key's citations in the
    group's spans did not fall after the removal: a sentence in a caption or
    table cell is deferred, and a sentence rewritten later in the judging loop is
    not found again, so an unsupported citation can still be in the paper. A key
    whose drop applied in one sentence and failed in another is both dropped and
    failed, and it blocks.

    Returns (tex, removals, dropped_keys, groups, failed_pairs), where groups is
    the applied grouping and failed_pairs is the failed (sentence, key) pairs,
    both for the report.

    Batch 48.2 (2026-11-20): the call passes method_section=METHOD_SECTION, so
    a running-prose sentence under the top-level Method heading whose citations
    of the keys are all parenthetical loses the keys and keeps its words
    (recorded under trimmed_method_sentence); a sentence WP2 would defer, and a
    trim WP2 would not accept as a rewrite, follow WP2. WP2's other callers do
    not pass it.
    """
    groups: list[dict[str, Any]] = []
    for sentence_text, key in drop_sentences:
        group = next(
            (item for item in groups if item["sentence_text"] == sentence_text),
            None,
        )
        if group is None:
            group = {"sentence_text": sentence_text, "keys": []}
            groups.append(group)
        if key not in group["keys"]:
            group["keys"].append(key)
    dropped_keys: list[str] = []
    failed_pairs: list[tuple[str, str]] = []
    removals: list[dict[str, Any]] = []
    for group in groups:
        wanted = set(group["keys"])
        spans = [
            (int(entry["sentence_start"]), int(entry["sentence_end"]))
            for entry in collect_citing_sentences(tex)
            if wanted.intersection(entry["keys"])
            and _normalized_sentence(
                tex[int(entry["sentence_start"]):int(entry["sentence_end"])]
            ) == group["sentence_text"]
        ]
        if not spans:
            failed_pairs.extend(
                (group["sentence_text"], key) for key in group["keys"]
            )
            continue
        before = {key: _count_citations(tex, {key}) for key in group["keys"]}
        tex, removal = remove_citations_by_sentence(
            tex,
            sorted(wanted),
            reason="the cited work does not support the sentence (citation fidelity judge)",
            spans=spans,
            method_section=METHOD_SECTION,
        )
        removals.append(removal)
        for key in group["keys"]:
            if _count_citations(tex, {key}) < before[key]:
                if key not in dropped_keys:
                    dropped_keys.append(key)
            else:
                failed_pairs.append((group["sentence_text"], key))
    if dropped_keys:
        # Clean up empty punctuation-only parentheticals left behind when
        # all \parencite{} items inside "(...; ...)" were stripped (e.g. "(;;)").
        tex = re.sub(r"[ \t]*\(\s*(?:[;,]\s*)+\)", "", tex)
        tex = re.sub(r"[ \t]*\(\s*\)", "", tex)
    return tex, removals, dropped_keys, [
        {"sentence": group["sentence_text"][:200], "keys": list(group["keys"])}
        for group in groups
    ], failed_pairs


def run_citation_fidelity(
    run_dir: str | os.PathLike[str],
    results: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    llm: Optional[Judge] = None,
    *,
    extra_records: Optional[Iterable[Mapping[str, Any]]] = None,
    max_sentences: Optional[int] = None,
    run_guard: Any = None,
) -> dict[str, Any]:
    """Judge every citing sentence; rewrite or drop unsupported citations.

    Parameters
    ----------
    run_dir:
        The run directory (contains paper.tex, references.bib and the
        literature context JSON files).
    results:
        The run results object; read only to locate metadata, never judged.
    config:
        The pipeline config (model id for the judge comes from it via
        literature.citation_fidelity / the provider resolver).
    llm:
        Optional judge callable prompt -> response. When omitted the
        configured DeepSeek judge is used; when no judge is available the
        step records judge_unavailable and changes nothing.
    extra_records:
        Additional cited-work records (finalize may pass the Writer pool).
    max_sentences:
        Optional cap for a cheap smoke test.

    Returns the report dict (also written to citation_fidelity.json). The
    paper.tex and references.bib are edited in place only when an action is
    taken; every judgment is recorded.
    """
    root = Path(run_dir)
    paper_path = root / "paper.tex"
    report: dict[str, Any] = {
        "schema": "citation_fidelity_v1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(root),
        "status": "ran",
        "judge": {"mode": "unavailable", "provider": None, "model": None},
        "n_sentences": 0,
        "n_citations": 0,
        "n_abstract_missing": 0,
        "judgments": [],
        "dropped_keys": [],
        "rewritten_sentences": [],
        "summary": _summary([]),
        "pass": False,
        "reason": "",
    }
    if not paper_path.exists():
        report["status"] = "skipped"
        report["reason"] = "paper.tex not found"
        _write_report(root, report)
        return report
    tex = paper_path.read_text(encoding="utf-8")
    bib_path = root / "references.bib"
    bib_text = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""

    injected = llm is not None
    judge: Optional[Any] = llm
    if judge is None:
        judge = make_citation_judge(
            config,
            output_dir=str(root),
            run_guard=run_guard,
            stage="VERIFYING",
        )
    if judge is None:
        report["status"] = "judge_unavailable"
        report["reason"] = (
            "no DeepSeek judge (offline, missing key, or network defaults "
            "disabled); no judgment was made and no citation was changed"
        )
        _write_report(root, report)
        return report
    report["judge"] = _judge_descriptor(judge, injected)
    index = load_abstract_index(root, extra_records=extra_records)
    # Batch 48.1: the judge reads the values the paper prints, not key names.
    printed = printed_values(root)

    sentences = collect_citing_sentences(tex)
    if max_sentences is not None:
        sentences = sentences[: max(0, int(max_sentences))]
    report["n_sentences"] = len(sentences)
    report["n_citations"] = sum(len(sentence["keys"]) for sentence in sentences)

    judgments: list[dict[str, Any]] = []
    drops_by_span: list[tuple[int, int, str]] = []
    drop_sentences: list[tuple[str, str]] = []
    rewrites: list[dict[str, Any]] = []
    # Phase 1j WP2: a rewrite changes the text length; every later sentence's
    # offsets move by the same amount.
    shift = 0
    for sentence in sentences:
        span_start = int(sentence["sentence_start"]) + shift
        span_end = int(sentence["sentence_end"]) + shift
        original_sentence = tex[span_start:span_end]
        readable = _strip_tex(original_sentence, printed)
        section = section_at(tex, span_start)
        for key in sentence["keys"]:
            work = lookup_work(index, key)
            judgment: dict[str, Any] = {
                "key": key,
                "section": section,
                "sentence": readable[:500],
                "label": NOT_JUDGED,
                "reason": "",
                "action": "kept",
            }
            if work is None:
                judgment["reason"] = "cited work not found in the run artifacts"
                judgments.append(judgment)
                report["n_abstract_missing"] += 1
                continue
            if not str(work.get("abstract") or "").strip():
                judgment["reason"] = "cited work has no abstract in the run artifacts"
                judgments.append(judgment)
                report["n_abstract_missing"] += 1
                continue
            prompt = build_judge_prompt(readable, work)
            label, reason, attempts, error = _judge_label_with_retry(judge, prompt)
            judgment["attempts"] = attempts
            if label is None:
                judgment["label"] = NOT_JUDGED
                judgment["reason"] = error or "judge call failed"
                judgments.append(judgment)
                continue
            judgment["label"] = label
            judgment["reason"] = reason
            if label == UNSUPPORTED:
                rewritten = _contract_rewrite(original_sentence, judge)
                if rewritten is not None and rewritten != original_sentence:
                    rewritten_sentence = rewritten
                    re_prompt = build_judge_prompt(
                        _strip_tex(rewritten_sentence, printed), work
                    )
                    try:
                        re_label, re_reason = parse_judge_response(judge(re_prompt))
                    except Exception:  # noqa: BLE001
                        re_label = None
                    if re_label == SUPPORTED:
                        tex = (
                            tex[:span_start]
                            + rewritten_sentence
                            + tex[span_end:]
                        )
                        judgment["action"] = "rewritten"
                        judgment["rewrite"] = rewritten_sentence[:500]
                        judgment["rejudge"] = {"label": re_label, "reason": re_reason}
                        rewrites.append(
                            {
                                "key": key,
                                "section": section,
                                "before": readable[:500],
                                "after": _strip_tex(rewritten_sentence, printed)[:500],
                            }
                        )
                        # The span was replaced; remaining keys in this
                        # sentence are judged against the original wording,
                        # which is what was rewritten, so keep going.
                        shift += len(rewritten_sentence) - (span_end - span_start)
                        span_end = span_start + len(rewritten_sentence)
                        original_sentence = rewritten_sentence
                        judgments.append(judgment)
                        continue
                judgment["action"] = "citation_dropped"
                drops_by_span.append((span_start, span_end, key))
                drop_sentences.append((_normalized_sentence(tex[span_start:span_end]), key))
            judgments.append(judgment)

    # Phase 1j WP2: an unsupported citation leaves with its whole sentence (or
    # only from a parenthetical list that keeps another source). The pre-1j
    # token drop removed narrative citations and left their verbs behind ("...
    # achievement. show with New York City administrative data ..."). The
    # sentences are found again by their text: a rewrite earlier in the loop
    # can move every later offset.
    tex, removals, dropped_keys, drop_groups, failed_pairs = apply_citation_drops(
        tex, drop_sentences
    )
    report["citation_removals"] = removals
    report["drop_groups"] = drop_groups
    # Round nine (N10 Part 2): the count is per pair, not per key. A key whose
    # drop applied in one sentence and failed in another still blocks, so
    # drop_not_applied lists every key with a failed pair and
    # unsupported_remaining counts the failed pairs themselves.
    drop_not_applied = sorted({key for _sentence, key in failed_pairs})
    report["drop_not_applied"] = drop_not_applied
    report["n_drop_not_applied"] = len(drop_not_applied)
    report["failed_drops"] = [
        {"sentence": sentence[:200], "key": key}
        for sentence, key in failed_pairs
    ]
    report["n_failed_drops"] = len(failed_pairs)
    if dropped_keys:
        report["dropped_keys"] = sorted(set(dropped_keys))
        # A bibliography entry is removed only when no sentence cites the key
        # any more; the bibliography is generated from the run's pool.
        still_cited = {
            cited
            for cited in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^{}]*)\}", tex)
            for cited in [part.strip() for part in cited.split(",")]
            if cited
        }
        removable = sorted(set(drop) for drop in report["dropped_keys"] if drop not in still_cited)
        if bib_text and removable:
            bib_text, n_removed = remove_bib_entries(bib_text, removable)
            report["bibliography_entries_removed"] = n_removed
    report["rewritten_sentences"] = rewrites
    report["judgments"] = judgments
    report["summary"] = _summary(judgments)
    # Round nine (N10 Part 2): one count per failed (sentence, key) pair, so a
    # key that failed in one sentence counts even when it dropped in another.
    unsupported_remaining = len(failed_pairs)
    report["unsupported_remaining"] = unsupported_remaining
    metrics = citation_report_metrics(report)
    report.update({
        "n_judged_calls": metrics["n_judged_calls"],
        "n_unparsable": metrics["n_unparsable"],
        "n_call_failed": metrics["n_call_failed"],
        "n_unjudged": metrics["n_unjudged"],
        "unjudged_share": metrics["unjudged_share"],
    })
    report["pass"] = unsupported_remaining == 0 and not drop_not_applied
    if not judgments:
        report["reason"] = "no citing sentences found"
    elif drop_not_applied:
        report["reason"] = (
            "citation drop could not be applied mechanically for "
            + str(len(drop_not_applied)) + " citation(s): "
            + ", ".join(drop_not_applied[:5])
        )
    elif not report["pass"]:
        report["reason"] = (
            "unsupported citations remain: " + str(unsupported_remaining)
        )

    if dropped_keys or rewrites:
        paper_path.write_text(tex, encoding="utf-8")
        if bib_path.exists() and report.get("bibliography_entries_removed"):
            bib_path.write_text(bib_text, encoding="utf-8")
    _write_report(root, report)
    return report


# ---------------------------------------------------------------------------
# Reader for downstream checks (gate track)
# ---------------------------------------------------------------------------


def _citation_check_did_not_run(detail: str) -> list[dict[str, Any]]:
    """A blocking finding for a citation check that did not run.

    Round two (owner-approved 2026-11-07): a missing, unreadable or
    unparseable report, or a report whose own status says the check was
    skipped, is the same release condition as judge_unavailable -- the check
    did not run -- so it maps onto the existing canonical code
    citation_fidelity_judge_unavailable. Two new canonical codes would only
    distinguish the cause, which the detail already names, and would grow the
    release list for no behavioural gain.
    """
    return [
        {
            "code": "citation_fidelity_judge_unavailable",
            "detail": detail,
            "fail_closed": True,
            "severity": "error",
        }
    ]


def citation_fidelity_findings(run_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Findings the release gate can map to fact codes (Phase 1j Part 3 rules).

    Rule 1: an unparsable or failed judge answer is an ADVISORY
    citation_fidelity_unjudged finding with its count, and the no-abstract
    citations are counted apart. Rule 2: a citation marked for dropping whose
    drop could not be applied is counted as remaining and BLOCKS
    (citation_drop_not_applied). Rule 3: release is BLOCKED when the check did
    not run -- the report is judge_unavailable, or more than 10% of the paper's
    judged calls (no-abstract ones left out) came back unparsable or failed
    (citation_fidelity_unjudged_excessive). Rule 5: a parsed unsupported label
    stays ADVISORY until its false-positive rate is measured, so
    citation_unsupported_remaining is not blocking.

    Round two (owner-approved 2026-11-07): the check must have RUN. A report
    with no file, an unreadable file, a file that is not a JSON object, a
    report whose own status says the check was skipped, or a report whose
    counts cannot be read now BLOCKS release with the existing canonical code
    citation_fidelity_judge_unavailable (see _citation_check_did_not_run for
    why no new codes were added). The records always write a report in 1j;
    this rule is for the run whose citation step crashed or was skipped.
    """
    path = Path(run_dir) / REPORT_NAME
    if not path.exists():
        return _citation_check_did_not_run(
            "no citation_fidelity.json in the run directory: the citation check did not run"
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _citation_check_did_not_run(
            "citation_fidelity.json could not be read (" + type(exc).__name__
            + "): the citation check did not run"
        )
    if not isinstance(report, Mapping):
        return _citation_check_did_not_run(
            "citation_fidelity.json is not a JSON object: the citation check did not run"
        )
    status = str(report.get("status") or "")
    if status == "judge_unavailable":
        return [
            {
                "code": "citation_fidelity_judge_unavailable",
                "detail": str(report.get("reason") or ""),
                "fail_closed": True,
                "severity": "error",
            }
        ]
    if status == "skipped":
        return _citation_check_did_not_run(
            "the citation check was skipped ("
            + str(report.get("reason") or "no reason recorded")
            + "): it did not run"
        )
    try:
        metrics = citation_report_metrics(report)
    except (TypeError, ValueError) as exc:
        return _citation_check_did_not_run(
            "citation_fidelity.json counts could not be read (" + type(exc).__name__
            + "): the citation check did not run"
        )
    findings: list[dict[str, Any]] = []
    if metrics["n_unjudged"]:
        findings.append(
            {
                "code": "citation_fidelity_unjudged",
                "detail": (
                    str(metrics["n_unjudged"]) + " of "
                    + str(metrics["n_judged_calls"])
                    + " judge calls were unjudged (unparsable or failed); "
                    + str(metrics["n_abstract_missing"])
                    + " citation(s) had no abstract and are counted apart"
                ),
                "n": metrics["n_unjudged"],
                "fail_closed": False,
                "severity": "warning",
            }
        )
        share = metrics["unjudged_share"]
        if share is not None and share > MAX_UNJUDGED_SHARE:
            findings.append(
                {
                    "code": "citation_fidelity_unjudged_excessive",
                    "detail": (
                        str(metrics["n_unjudged"]) + " of "
                        + str(metrics["n_judged_calls"])
                        + " judge calls unjudged ("
                        + format(share, ".1%") + "), above the "
                        + format(MAX_UNJUDGED_SHARE, ".0%")
                        + " release limit; the no-abstract citations are excluded"
                    ),
                    "n": metrics["n_unjudged"],
                    "fail_closed": True,
                    "severity": "error",
                }
            )
    if metrics["n_drop_not_applied"]:
        findings.append(
            {
                "code": "citation_drop_not_applied",
                "detail": (
                    str(metrics["n_drop_not_applied"])
                    + " citation(s) were marked for dropping but the drop could "
                    "not be applied mechanically: "
                    + ", ".join(metrics["drop_not_applied"][:5])
                ),
                "n": metrics["n_drop_not_applied"],
                "fail_closed": True,
                "severity": "error",
            }
        )
    remaining = metrics["n_unsupported_remaining"]
    if remaining:
        findings.append(
            {
                "code": "citation_unsupported_remaining",
                "detail": f"{remaining} unsupported citation(s) remain",
                "n": remaining,
                "fail_closed": False,
                "severity": "warning",
            }
        )
    only_partly = int((report.get("summary") or {}).get("partly_supported") or 0)
    if only_partly:
        findings.append(
            {
                "code": "citation_partly_supported",
                "detail": f"{only_partly} sentence(s) are only partly supported by the cited abstract",
                "n": only_partly,
                "fail_closed": False,
                "severity": "warning",
            }
        )
    return findings
