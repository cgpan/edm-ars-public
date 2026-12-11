"""Obligations the manuscript owes the review, and whether it paid them.

The Critic runs before the Writer, so a finding it addresses to the
Writer cannot be a request to re-run anything -- the Writer has not run.
It is a condition on the paper that does not exist yet.

Until now there was no channel for that at all. Across 19 archived runs
the Critic addressed 41 findings to the Writer, a third of everything it
found, and its own validator deleted every one before the report was
saved. Six of those runs carry the receipt: ``revision_instructions
targeted unknown agent 'Writer'; ignored``. The discarded instructions
were not cosmetic -- "the RQ promises subgroup fairness analysis on
X1SEX, X1RACE and X1SES, but subgroup_performance is empty", "state the
analyzed n for the DIF model, not the full-sample n", "the SES bins are
labelled
with numeric ranges that are not interpretable to readers".

An obligation here carries its own test. It closes when the test passes
against the produced manuscript, never because an agent reported
compliance -- the one instruction whose disposition is documented in
both directions was *applied without disclosure*, which is its own
defect.

The tests are deliberately weak and deliberately deterministic. A weak
test that runs is worth more than a strong one that needs a judge: the
flagship case is satisfied by asking whether the instructed number
appears anywhere in ``paper.tex``, and the paper that ignored it
contains neither that number nor its unpunctuated form.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

__all__ = [
    "Obligation",
    "derive_obligations",
    "evaluate_obligations",
    "render_for_writer",
    "mask_superseded",
    "record_obligations",
    "review_report_view",
    "superseded_key_citations",
    "superseded_only_counts",
    "typed_numbers",
    "withhold_superseded",
    "writer_obligations",
]


@dataclass
class Obligation:
    """One thing the manuscript must do, and how to tell whether it did.

    ``assert_kind``:
        ``tex_contains``  -- every string in ``assert_values`` appears.
        ``tex_absent``    -- no string in ``assert_values`` appears.
        ``manual``        -- no deterministic test; reported as open.
    """

    id: str
    source: str
    severity: str
    instruction: str
    assert_kind: str = "manual"
    assert_values: list[str] = field(default_factory=list)
    status: str = "open"
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


#: Numerals worth requiring. A bare "5" or a year would bind to almost
#: any manuscript and make the test meaningless.
_NUMERAL = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{3,}(?:\.\d+)?|\d+\.\d{2,})(?![\w])")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
#: An instruction that asks for something to be REMOVED, not added.
_NEGATIVE = re.compile(
    r"\b(?:must not|should not|do not|don't|never|remove|delete|drop|avoid|"
    r"stop (?:calling|describing|reporting))\b",
    re.IGNORECASE,
)


def _significant_numerals(text: str) -> list[str]:
    out: list[str] = []
    for m in _NUMERAL.finditer(text):
        tok = m.group(1)
        bare = tok.replace(",", "")
        if _YEAR.match(bare):
            continue
        if tok not in out:
            out.append(tok)
    return out


def derive_obligations(review_report: dict | None) -> list[Obligation]:
    """Build obligations from a review report.

    Two sources, in order of preference:

    1. ``review_report["writer_obligations"]`` -- if the Critic supplied
       explicit records, use them verbatim. This is the good path.
    2. ``revision_instructions["Writer"]`` and any ``issues[*]`` whose
       ``target_agent`` is ``Writer`` -- free text, from which a test is
       derived by taking the significant numerals the instruction names.

    Deriving a test from prose is crude and that is the point: it costs
    nothing, it needs no judge, and on the one archived instruction whose
    outcome is documented it is exactly sufficient.
    """
    if not isinstance(review_report, dict):
        return []
    out: list[Obligation] = []
    seen: set[str] = set()

    explicit = review_report.get("writer_obligations")
    if isinstance(explicit, list):
        for i, rec in enumerate(explicit):
            if not isinstance(rec, dict) or not rec.get("instruction"):
                continue
            vals = rec.get("assert_values")
            if isinstance(vals, str):
                vals = [vals]
            out.append(
                Obligation(
                    id=str(rec.get("id") or f"WO{i + 1:02d}"),
                    source="critic.writer_obligations",
                    severity=str(rec.get("severity") or "major"),
                    instruction=str(rec["instruction"]),
                    assert_kind=str(rec.get("assert_kind") or "manual"),
                    assert_values=[str(v) for v in (vals or [])],
                )
            )
            seen.add(str(rec["instruction"]).strip())

    def _add(text: str, severity: str, source: str) -> None:
        text = (text or "").strip()
        if not text or text in seen:
            return
        seen.add(text)
        nums = _significant_numerals(text)
        if nums and not _NEGATIVE.search(text):
            kind, values = "tex_contains", nums[:4]
        else:
            kind, values = "manual", []
        out.append(
            Obligation(
                id=f"WO{len(out) + 1:02d}",
                source=source,
                severity=severity,
                instruction=text,
                assert_kind=kind,
                assert_values=values,
            )
        )

    ri = review_report.get("revision_instructions")
    if isinstance(ri, dict) and ri.get("Writer"):
        _add(str(ri["Writer"]), "major", "revision_instructions.Writer")

    for section in review_report.values():
        if not isinstance(section, dict):
            continue
        for issue in section.get("issues") or []:
            if not isinstance(issue, dict):
                continue
            if str(issue.get("target_agent") or "") != "Writer":
                continue
            text = issue.get("recommendation") or issue.get("description") or ""
            _add(str(text), str(issue.get("severity") or "minor"), "issues[target_agent=Writer]")
    return out


def _normalize(tex: str) -> str:
    """Make numeral matching survive LaTeX's spacing macros.

    ``4{,}312`` and ``4,312`` and ``4312`` are the same number to a
    reader and three different strings to ``in``.
    """
    t = tex.replace("{,}", ",").replace("\\,", ",").replace(" ", "")
    return t


def evaluate_obligations(
    obligations: list[Obligation], paper_tex: str | None
) -> list[Obligation]:
    """Close each obligation whose test passes against *paper_tex*.

    An obligation with no deterministic test stays ``open`` and says so.
    It is not a failure; it is a thing nobody checked, which is the
    honest report.
    """
    if paper_tex is None:
        for ob in obligations:
            ob.status = "unknown"
            ob.detail = "no manuscript to check against"
        return obligations

    tex = _normalize(paper_tex)
    for ob in obligations:
        if ob.assert_kind == "tex_contains" and ob.assert_values:
            missing = [
                v
                for v in ob.assert_values
                if v not in tex and v.replace(",", "") not in tex.replace(",", "")
            ]
            ob.status = "closed" if not missing else "open"
            ob.detail = (
                "all required values present"
                if not missing
                else f"absent from the manuscript: {', '.join(missing)}"
            )
        elif ob.assert_kind == "tex_absent" and ob.assert_values:
            present = [v for v in ob.assert_values if v in tex]
            ob.status = "closed" if not present else "open"
            ob.detail = (
                "none of the forbidden values appear"
                if not present
                else f"still present: {', '.join(present)}"
            )
        else:
            ob.status = "unchecked"
            ob.detail = "no deterministic test; requires a reader"
    return obligations


def render_for_writer(obligations: list[Obligation]) -> str:
    """The block the Writer sees. Empty string when there is nothing.

    The Writer already receives ``review_report.json`` as raw JSON, and
    receiving it changed nothing -- its prompt has no rule telling it to
    act on anything in there, and an undifferentiated blob is not an
    instruction. This block is.
    """
    if not obligations:
        return ""
    lines = [
        "## Obligations from the Critic — address every one",
        "",
        "These are findings the Critic addressed to you specifically. They",
        "are not background: the manuscript is checked against them after",
        "you write it, and each one names what has to appear. Where an",
        "obligation gives a number, print that number rather than a",
        "different one or none.",
        "",
    ]
    for ob in obligations:
        lines.append(f"- [{ob.severity}] ({ob.id}) {ob.instruction}")
        if ob.assert_kind == "tex_contains" and ob.assert_values:
            lines.append(
                f"    The paper must contain: {', '.join(ob.assert_values)}"
            )
        elif ob.assert_kind == "tex_absent" and ob.assert_values:
            lines.append(
                f"    The paper must NOT contain: {', '.join(ob.assert_values)}"
            )
    lines.append("")
    return "\n".join(lines)


def summarize(obligations: list[Obligation]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for ob in obligations:
        counts[ob.status] = counts.get(ob.status, 0) + 1
    return {
        "n_obligations": len(obligations),
        "by_status": counts,
        "compliance_rate": (
            counts.get("closed", 0) / len(obligations) if obligations else None
        ),
        "obligations": [ob.to_dict() for ob in obligations],
    }


# ---------------------------------------------------------------------------
# Phase 1j batch 34: obligations that ask for a superseded figure
# ---------------------------------------------------------------------------

#: When the analysis engine supplied the estimates, the positivity guard's
#: counts (measured on the training split) and the analysis code's own trim
#: figures and sample size are not the analysed population, and the agents
#: no longer see them (src/results_view.py). An obligation that asks the
#: Writer to print one would still hold the paper to it: five of the eight
#: recorded engine runs with a guard record carry one, six in all (round
#: 106's WO07: "n_treated_used 5,622, n_control_used 3,747"), and released
#: p1j_r2_x1mtheff_x4college_r1 prints
#: its WO06's "13,924 ... of whom 3,851 are treated and 7,397". Such an
#: obligation is withheld from the Writer and kept in obligations.json, with
#: its reason. A value counts only as a whole number of 10 or more that the
#: superseded records hold and no other part of the run's results or data
#: report that an agent sees holds (a small number or a shared one names too
#: much to withhold on; the Analyst's own "_analyst" records are seen by no
#: agent).
WITHHELD = "withheld"
MIN_WITHHELD_COUNT = 10
WITHHELD_VIEW_TEXT = (
    "[withheld from this view: an instruction of the Critic's that asks for a figure only "
    "the records the analysis engine's population supersedes hold (the positivity guard's, "
    "measured on the training split, or the analysis code's own); kept in obligations.json]"
)


def _whole_numbers(node: Any, out: set) -> None:
    """Whole numbers of 10 or more in a record, leaving out the Analyst's own
    superseded records (keys ending in "_analyst"), which no agent sees
    (src.results_view.is_superseded_key)."""
    from src.results_view import is_superseded_key

    if isinstance(node, bool):
        return
    if isinstance(node, int):
        if node >= MIN_WITHHELD_COUNT:
            out.add(node)
    elif isinstance(node, float):
        if node == node and node.is_integer() and node >= MIN_WITHHELD_COUNT:
            out.add(int(node))
    elif isinstance(node, dict):
        for key, value in node.items():
            if not is_superseded_key(key):
                _whole_numbers(value, out)
    elif isinstance(node, list):
        for value in node:
            _whole_numbers(value, out)


def superseded_only_counts(results: dict | None, data_report: dict | None) -> set:
    """Whole numbers of 10 or more that only the superseded records hold.

    Empty unless the analysis engine supplied the estimates
    (src.results_view.engine_population).
    """
    from src.results_view import (
        ENGINE_SUPERSEDED_DATA_REPORT,
        ENGINE_SUPERSEDED_RESULTS,
        engine_population,
        is_superseded_key,
    )

    if engine_population(results) is None:
        return set()
    superseded: set = set()
    elsewhere: set = set()
    for record, names in ((results, ENGINE_SUPERSEDED_RESULTS), (data_report, ENGINE_SUPERSEDED_DATA_REPORT)):
        for name, value in (record or {}).items():
            if is_superseded_key(name):
                continue  # the Analyst's own record: no agent sees it, so it is not "elsewhere"
            _whole_numbers(value, superseded if name in names else elsewhere)
    return superseded - elsewhere


def _whole(value: Any) -> int | None:
    """An int, or a float with no fraction, as an int; else None (booleans too)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == value and value.is_integer():
        return int(value)
    return None


def _as_count(value: Any) -> int | None:
    text = str(value).replace(",", "").strip()
    return int(text) if text.isdigit() else None


def withhold_superseded(
    obligations: list[Obligation], results: dict | None, data_report: dict | None
) -> list[Obligation]:
    """The obligations still addressed to the Writer.

    Each ``tex_contains`` obligation with a value that only a superseded
    record holds takes the status "withheld" and says why in its detail; it
    keeps its text and values for the record and is not evaluated.
    """
    only = superseded_only_counts(results, data_report)
    kept: list[Obligation] = []
    for ob in obligations:
        hits = [
            value for value in ob.assert_values
            if (count := _as_count(value)) is not None and count in only
        ]
        if ob.assert_kind == "tex_contains" and hits:
            ob.status = WITHHELD
            ob.detail = (
                "withheld from the Writer: " + ", ".join(hits) + " is held only by records the "
                "analysis engine's population supersedes (the positivity guard's, measured on the "
                "training split, or the analysis code's own); the estimation population is "
                "results.engine.population"
            )
        else:
            kept.append(ob)
    return kept


#: A number of its own in a passage of text: "5,622", "5{,}622" or "5622";
#: not one inside an identifier ("WO14", "X1SES14", "an_14") or a decimal,
#: and not a percentage ("62%").
_TEXT_NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:(?:,|\{,\})\d{3})+|\d+)(?![\w%]|[.,]\d)")
MASK = "[a figure the analysis engine's population supersedes]"


def mask_superseded(text: str, only: set) -> str:
    """The text with each figure that only the superseded records hold masked."""
    if not only or not isinstance(text, str):
        return text

    def mask_one(match: "re.Match[str]") -> str:
        value = int(match.group(1).replace("{,}", "").replace(",", ""))
        return MASK if value in only else match.group(0)

    return _TEXT_NUMBER.sub(mask_one, text)


def writer_obligations(
    review_report: dict | None, results: dict | None, data_report: dict | None
) -> list[Obligation]:
    """The obligations the Writer is told: none that is withheld, and in the
    others' text and values each superseded-only figure masked (the same rule
    as review_report_view). The records themselves are not changed."""
    only = superseded_only_counts(results, data_report)
    kept = withhold_superseded(derive_obligations(review_report), results, data_report)
    if not only:
        return kept
    return [
        replace(
            ob,
            instruction=mask_superseded(ob.instruction, only),
            assert_values=[mask_superseded(value, only) for value in ob.assert_values],
        )
        for ob in kept
    ]


def review_report_view(
    review_report: dict | None, results: dict | None, data_report: dict | None
) -> dict:
    """The review report the Writer reads, without the superseded figures.

    When the analysis engine supplied the estimates, a withheld obligation's
    record, or the issue whose text it is, gives way whole to a descriptor;
    in every other passage each figure that only the superseded records hold
    is masked, and the rest of the passage stays (round 106's "use 11,470",
    in a finding addressed to the Writer's rewrite, loses its number; a
    finding that points to the engine's figure keeps it). The report on disk
    keeps every word. Pure: the input is never changed.
    """
    if not isinstance(review_report, dict):
        return {}
    only = superseded_only_counts(results, data_report)
    if not only:
        return review_report
    obligations = derive_obligations(review_report)
    withhold_superseded(obligations, results, data_report)
    texts = {ob.instruction.strip() for ob in obligations if ob.status == WITHHELD}

    def withheld(value: Any) -> bool:
        return isinstance(value, str) and value.strip() in texts

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if any(withheld(node.get(key)) for key in ("instruction", "recommendation", "description")):
                return WITHHELD_VIEW_TEXT
            return {key: walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(value) for value in node]
        if withheld(node):
            return WITHHELD_VIEW_TEXT
        if isinstance(node, str):
            return mask_superseded(node, only)
        if _whole(node) in only:
            # A figure stored as a JSON number ("value_after": 3851.0 in a
            # number check of the Critic's) is masked like one in a sentence.
            return MASK
        return node

    return walk(review_report)


def record_obligations(
    review_report: dict | None,
    results: dict | None,
    data_report: dict | None,
    paper_tex: str | None,
) -> dict[str, Any]:
    """The obligations.json record: every obligation, the withheld ones too.

    Those addressed to the Writer are evaluated against the manuscript; a
    withheld one is not, and its detail says, as a monitor, which of its
    superseded values (those that withheld it) the manuscript prints all the
    same.
    """
    obligations = derive_obligations(review_report)
    if not obligations:
        return {}
    addressed = withhold_superseded(obligations, results, data_report)
    evaluate_obligations(addressed, paper_tex)
    cited = None
    only: set = set()
    if paper_tex is not None:
        from src.results_view import engine_population

        if engine_population(results) is not None:
            cited = superseded_key_citations(paper_tex)
        only = superseded_only_counts(results, data_report)
    if only:
        typed = typed_numbers(paper_tex)
        for ob in obligations:
            if ob.status != WITHHELD:
                continue
            printed = [value for value in ob.assert_values if _as_count(value) in only and _as_count(value) in typed]
            ob.detail += "; typed in the manuscript all the same: " + (", ".join(printed) if printed else "none")
    summary = summarize(obligations)
    if cited is not None:
        # How often the manuscript cites a superseded key through \val, a
        # leak no typed number shows.
        summary["superseded_key_citations"] = cited
    return summary


#: A citation's or a \val's argument: its words are keys, not numbers of the text.
_KEYED_ARGUMENT = re.compile(
    r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|val|ref|eqref|autoref|cref|label|input|include)\*?(?:\[[^\]]*\])*\{[^{}]*\}"
)
_VAL_KEY = re.compile(r"\\val\{([^{}]+)\}")


def typed_numbers(paper_tex: str) -> set:
    """The whole numbers typed in a manuscript, outside citation (\\cite, \\parencite,
    \\textcite ...), \\val and label arguments; "5\\,622" read as 5,622."""
    stripped = _KEYED_ARGUMENT.sub(" ", paper_tex or "").replace("\\,", ",")
    return {int(m.group(1).replace("{,}", "").replace(",", "")) for m in _TEXT_NUMBER.finditer(stripped)}


def superseded_key_citations(paper_tex: str) -> int:
    """How many \\val citations in a manuscript name a key the engine's population supersedes."""
    from src.results_view import engine_superseded_key

    return sum(1 for m in _VAL_KEY.finditer(paper_tex or "") if engine_superseded_key(m.group(1).strip()))
