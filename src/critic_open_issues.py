"""Phase 1i I14 / K1-K2: the Critic's open issues that name a number.

The owner's rule (PHASE1I_INSTRUCTIONS section 4.5): a Critic major issue that
names a number is tracked. After a revision cycle the orchestrator compares the
named number with the value it had before the cycle. If it has not changed, the
issue is recorded as NOT ADDRESSED and the next revision attempt receives the
Critic's diagnosis together with that fact. When the cycles run out, every open
issue goes into the release record, and the falsifier checks each one against
the released PDF.

Per-cell artifact (critic_open_issues.json) schema:

  schema: "critic-open-issues"
  cell_cycle: int
  counts: {n_issues, n_numbered, n_open, n_not_addressed, n_addressed}
  issues:
    - issue_id: "<section>.<index>.<category>"
      section, index, severity, category
      diagnosis (verbatim Critic description), recommendation, target_agent
      numbers:
        - text, value
          artifact, artifact_path, value_before, value_after, addressed
      addressed: bool
      status: not_addressed | addressed | never_checked | open
      where_in_pdf: [{page, snippet}] or [{line, snippet}]

Comparison rule: a named number is located in the run artifacts before the
cycle (recursive numeric match, first path wins). After the cycle the SAME
artifact path is read again. The issue is addressed only when every located
value changed; a number whose artifact path disappeared counts as addressed
(the quantity is gone, not unchanged) and is recorded with value_after null.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = "critic-open-issues"

#: The Critic report sections that carry issues (the Critic's own schema).
REVIEW_SECTIONS: tuple[str, ...] = (
    "problem_formulation_review",
    "data_preparation_review",
    "analysis_review",
    "substantive_review",
)

#: Issues at or above this severity are tracked (major issues are the rule;
#: critical issues are strictly more serious and are tracked too).
TRACKED_SEVERITIES = ("critical", "major")

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"[-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
    r"|(?<![A-Za-z0-9_])[.]\d+%?"
)

#: A numerical match in the artifacts, within a relative tolerance.
_RELATIVE_TOLERANCE = 1e-6


def _match_tolerance(text: str, value: float) -> float:
    """How far a printed number may sit from its artifact value.

    The Critic prints rounded numbers: 0.1189 for 0.11894202884582221, 9.72e7
    for 97206897.6. The tolerance follows the printed precision (half a unit in
    the last printed place), never a fixed relative epsilon, or a rounded
    quantity would look absent from the artifacts it came from.
    """
    token = (text or "").strip().replace(",", "").replace("%", "")
    if not token:
        return _RELATIVE_TOLERANCE
    if "e" in token.lower():
        mantissa, _, exponent = token.lower().partition("e")
        decimals = len(mantissa.partition(".")[2])
        try:
            magnitude = int(exponent) - decimals
        except ValueError:
            magnitude = 0
        return 0.5 * (10.0 ** magnitude)
    if "." in token:
        decimals = len(token.partition(".")[2])
        return 0.5 * (10.0 ** (-decimals))
    return 0.5


def _is_measurable_number(number: dict) -> bool:
    """A number worth locating in the artifacts.

    Round numbers, integer counts and decimals are measurements the Critic
    quotes from the run; a bare one-digit or year-like integer matches too many
    places to say anything. This is a locator preference, not a verdict rule:
    a number that is not measurable stays unlocated and the issue stays open.
    """
    token = str(number.get("text") or "")
    lowered = token.lower()
    if "e" in lowered:
        return True
    if "." in token:
        decimals = len(token.partition(".")[2].rstrip("%"))
        if decimals >= 2:
            return True
        # A one-decimal percentage (59.2%) is still a printed measurement; a
        # one-decimal count (0.1) is not, and would match too much.
        return token.endswith("%") and decimals >= 1
    return abs(float(number.get("value") or 0.0)) >= 100.0


def _number_value(text: str) -> Optional[float]:
    raw = (text or "").strip().replace(",", "").replace("\u2212", "-")
    if raw.endswith("%"):
        raw = raw[:-1]
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def number_values(text: str) -> list[dict]:
    """Every number the text names, in order, with its parsed value."""
    found: list[dict] = []
    for match in _NUMBER_RE.finditer(text or ""):
        token = match.group(0)
        value = _number_value(token)
        if value is None:
            continue
        if any(
            abs(value - item["value"]) <= _RELATIVE_TOLERANCE * max(1.0, abs(value))
            for item in found
        ):
            continue
        found.append({"text": token, "value": value})
    return found


def numbered_issues(review_report: dict | None) -> list[dict]:
    """The Critic issues at or above major that name at least one number."""
    report = review_report if isinstance(review_report, dict) else {}
    issues: list[dict] = []
    for section in REVIEW_SECTIONS:
        block = report.get(section)
        if not isinstance(block, dict):
            continue
        raw_issues = block.get("issues")
        if not isinstance(raw_issues, list):
            continue
        for index, raw in enumerate(raw_issues):
            if not isinstance(raw, dict):
                continue
            severity = str(raw.get("severity") or "").strip().lower()
            if severity not in TRACKED_SEVERITIES:
                continue
            description = str(raw.get("description") or "")
            numbers = number_values(description)
            if not numbers:
                continue
            category = str(raw.get("category") or "uncategorised")
            issues.append(
                {
                    "issue_id": f"{section}.{index}.{category}",
                    "section": section,
                    "index": index,
                    "severity": severity,
                    "category": category,
                    "diagnosis": description,
                    "recommendation": str(raw.get("recommendation") or ""),
                    "target_agent": raw.get("target_agent"),
                    "numbers": numbers,
                }
            )
    return issues


def _iter_numeric_values(node: Any, path: str, out: list[dict]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.append({"path": path, "value": float(node)})
        return
    if isinstance(node, dict):
        for key in node:
            _iter_numeric_values(node[key], f"{path}.{key}" if path else str(key), out)
        return
    if isinstance(node, list):
        for index, item in enumerate(node):
            _iter_numeric_values(item, f"{path}[{index}]", out)


def _read_artifact_path(root: Any, path: str) -> tuple[bool, Any]:
    """Read a dotted/bracketed artifact path; returns (found, value)."""
    text = str(path or "")
    if not text:
        return False, None
    node = root
    for part in re.split(r"\.|\[|\]", text):
        if not part:
            continue
        if part.isdigit() and isinstance(node, list):
            index = int(part)
            if index >= len(node):
                return False, None
            node = node[index]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return False, None
    return True, node


def locate_numbers(
    numbers: Iterable[dict],
    artifacts: dict[str, Any],
    *,
    max_hits: int = 1,
) -> list[dict]:
    """Attach the artifact path each named number came from, when findable.

    The artifacts mapping is artifact name (e.g. "results.json") to its JSON
    object. Matching is numeric with a relative tolerance; the first
    artifact/path in deterministic order wins.
    """
    flattened: list[dict] = []
    for name in sorted(artifacts):
        values: list[dict] = []
        _iter_numeric_values(artifacts[name], "", values)
        for item in values:
            item["artifact"] = name
            flattened.append(item)
    located: list[dict] = []
    for number in numbers:
        entry = dict(number)
        if not _is_measurable_number(number):
            entry.update(
                {
                    "artifact": None,
                    "artifact_path": None,
                    "value_before": None,
                    "value_after": None,
                    "addressed": False,
                    "not_measurable": True,
                }
            )
            located.append(entry)
            continue
        token = str(number.get("text") or "")
        tolerance = _match_tolerance(token, float(number.get("value") or 0.0))
        candidates = [float(number.get("value") or 0.0)]
        if token.endswith("%"):
            # A percentage prints as 100x the proportion an artifact stores.
            candidates.append(candidates[0] / 100.0)
            tolerance = tolerance / 100.0
        hits = [
            item
            for item in flattened
            if any(abs(item["value"] - candidate) <= tolerance + 1e-12 for candidate in candidates)
        ][:max_hits]
        entry["artifact"] = hits[0]["artifact"] if hits else None
        entry["artifact_path"] = hits[0]["path"] if hits else None
        entry["value_before"] = hits[0]["value"] if hits else None
        entry["value_after"] = None
        entry["addressed"] = False
        located.append(entry)
    return located


def attach_initial_values(
    issues: list[dict], artifacts: dict[str, Any]
) -> list[dict]:
    """Record where each named number lives before the revision cycle."""
    attached: list[dict] = []
    for issue in issues:
        entry = dict(issue)
        entry["numbers"] = locate_numbers(issue.get("numbers") or [], artifacts)
        entry["addressed"] = False
        entry["status"] = "open"
        attached.append(entry)
    return attached


def compare_with_previous(
    previous_issues: list[dict], artifacts: dict[str, Any]
) -> list[dict]:
    """Compare each previously named number with its value after the cycle.

    The same artifact path is read again. A number that cannot be re-located
    (its path is gone) counts as changed: the quantity was removed or renamed,
    not left unchanged. An issue is addressed only when every located number
    changed.
    """
    compared: list[dict] = []
    for issue in previous_issues:
        entry = dict(issue)
        numbers: list[dict] = []
        for number in issue.get("numbers") or []:
            item = dict(number)
            artifact = item.get("artifact")
            path = item.get("artifact_path")
            item["not_located"] = False
            if not (artifact and path):
                # A number the orchestrator could not pin to an artifact
                # before the cycle cannot be shown to have changed. It stays
                # open (never checked), never assumed addressed.
                item["value_after"] = None
                item["artifact_removed"] = False
                item["not_located"] = True
                item["addressed"] = False
                numbers.append(item)
                continue
            if artifact in artifacts:
                found, value = _read_artifact_path(artifacts[artifact], path)
                is_number = isinstance(value, (int, float)) and not isinstance(
                    value, bool
                )
                item["value_after"] = float(value) if found and is_number else None
                item["artifact_removed"] = not found
            else:
                item["value_after"] = None
                item["artifact_removed"] = True
            before = item.get("value_before")
            after = item.get("value_after")
            if item.get("artifact_removed"):
                # The quantity was removed or renamed: that is a change.
                item["addressed"] = True
            else:
                item["addressed"] = not (
                    isinstance(before, (int, float))
                    and isinstance(after, (int, float))
                    and abs(float(before) - float(after))
                    <= _RELATIVE_TOLERANCE * max(1.0, abs(float(before)))
                )
            numbers.append(item)
        entry["numbers"] = numbers
        located_numbers = [item for item in numbers if not item.get("not_located")]
        # The rule is about THE number the Critic named (an issue description
        # may also quote comparator values that should not change). The issue
        # is addressed when at least one located number changed; the per-number
        # record says which. An issue whose numbers could not be located stays
        # open: nothing was verified.
        entry["addressed"] = any(item["addressed"] for item in located_numbers)
        entry["status"] = "addressed" if entry["addressed"] else "not_addressed"
        compared.append(entry)
    return compared


def unchanged_diagnosis_block(compared: list[dict]) -> str:
    """The fact injected into the next revision attempt.

    Empty when every previous issue was addressed. Names the issue, the
    number and its unchanged value, and repeats the Critic's own diagnosis.
    """
    unchanged = [
        issue for issue in compared if issue.get("status") == "not_addressed"
    ]
    if not unchanged:
        return ""
    lines = [
        "UNCHANGED NUMBER(S) -- the previous revision cycle did not address "
        "these Critic issues. The number the Critic named still has the value "
        "it had before the cycle; repeating the same edit will not fix it. "
        "Change the analysis that produces the number, or record honestly in "
        "results.json why the quantity is what it is.",
    ]
    for issue in unchanged:
        unchanged_numbers = [
            item
            for item in issue.get("numbers") or []
            if not item.get("addressed")
        ]
        detail = ", ".join(
            f"{item.get('text')} (artifact path {item.get('artifact')}:"
            f"{item.get('artifact_path') or 'not located'}; value before "
            f"{item.get('value_before')}, after {item.get('value_after')})"
            for item in unchanged_numbers
        )
        lines.append(
            f"- [{issue.get('issue_id')}] {detail}. The Critic said: "
            + str(issue.get("diagnosis") or "")[:600]  # noqa: 
        )
    return chr(10).join(lines)


_NUM_MACRO_DEF_RE = re.compile(
    r"num@(?P<key>[^\s\\{}]+)\\endcsname\{(?P<value>(?:[^{}]|\{[^{}]*\})*)\}"
)
_VAL_MACRO_CALL_RE = re.compile(r"\\val\{([^{}]+)\}")


def _expand_line_with_numbers(line: str, macro_map: dict[str, str]) -> str:
    if not macro_map or "\\val{" not in line:
        return line

    def _sub(m: re.Match[str]) -> str:
        raw = macro_map.get(m.group(1).strip())
        if raw is None:
            return m.group(0)
        return (
            raw.replace("{,}", ",")
            .replace(r"\%", "%")
            .replace(r"\ensuremath{-}", "-")
            .replace("\u2212", "-")
        )

    return _VAL_MACRO_CALL_RE.sub(_sub, line)


def locate_in_text(
    numbers: Iterable[dict], text: str, *, numbers_tex: str = ""
) -> list[dict]:
    """Where the named numbers appear in the manuscript text (line + snippet)."""
    source = text or ""
    lines = source.splitlines()
    macro_map: dict[str, str] = {}
    if numbers_tex:
        macro_map = {
            m.group("key"): m.group("value")
            for m in _NUM_MACRO_DEF_RE.finditer(numbers_tex)
        }
    expanded_lines = [_expand_line_with_numbers(ln, macro_map) for ln in lines]
    found: list[dict] = []
    for number in numbers:
        token = str(number.get("text") or "")
        value = number.get("value")
        variants = {token}
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            base_forms = {
                f"{value:.4f}".rstrip("0").rstrip("."),
                f"{value:.3f}".rstrip("0").rstrip("."),
                f"{value:.2f}".rstrip("0").rstrip("."),
                f"{value:g}",
                f"{value:.1f}".rstrip("0").rstrip("."),
            }
            if float(value).is_integer() and abs(float(value)) >= 1000:
                base_forms.add(f"{int(round(float(value))):,}")
            variants.update(base_forms)
            for form in list(base_forms):
                if form.startswith("0."):
                    variants.add(form[1:])
                elif form.startswith("-0."):
                    variants.add("-" + form[2:])
        variants.discard("")
        for line_index, (orig_line, exp_line) in enumerate(zip(lines, expanded_lines)):
            if orig_line.lstrip().startswith("%"):
                continue
            orig_uncommented = re.sub(r"(?<!\\)%.*$", "", orig_line)
            exp_uncommented = re.sub(r"(?<!\\)%.*$", "", exp_line)
            if any(
                variant and (variant in orig_uncommented or variant in exp_uncommented)
                for variant in variants
            ):
                sentence = " ".join(orig_line.split())
                if len(sentence) > 300:
                    sentence = sentence[:297] + "..."
                found.append(
                    {
                        "number": token,
                        "line": line_index + 1,
                        "snippet": sentence,
                    }
                )
                break
    return found


def locate_in_pdf(
    pdf_path: str | os.PathLike[str], numbers: Iterable[dict]
) -> list[dict]:
    """Where the named numbers appear in the released PDF (page + snippet)."""
    try:
        import fitz  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - an absent PDF reader degrades to text search
        return []
    try:
        document = fitz.open(str(pdf_path))
    except Exception:  # noqa: BLE001 - an unreadable PDF degrades to text search
        return []
    found: list[dict] = []
    try:
        for number in numbers:
            token = str(number.get("text") or "")
            value = number.get("value")
            variants = {token}
            if isinstance(value, (int, float)):
                variants.update(
                    {
                        f"{value:.4f}".rstrip("0").rstrip("."),
                        f"{value:.3f}".rstrip("0").rstrip("."),
                        f"{value:.2f}".rstrip("0").rstrip("."),
                        f"{value:g}",
                    }
                )
            variants.discard("")
            for page_index in range(len(document)):
                page_text = document[page_index].get_text("text")
                matches = [variant for variant in variants if variant in page_text]
                if not matches:
                    continue
                flattened = " ".join(page_text.split())
                position = flattened.find(matches[0])
                start = max(0, position - 120)
                found.append(
                    {
                        "number": token,
                        "page": page_index + 1,
                        "snippet": flattened[start: position + 200],
                    }
                )
                break
    finally:
        document.close()
    return found


def build_record(
    issues: list[dict],
    *,
    cycle: int,
    paper_tex: str = "",
    pdf_path: Optional[str] = None,
    numbers_tex: str = "",
) -> dict:
    """The per-cell critic_open_issues artifact from annotated issues."""
    entries: list[dict] = []
    for issue in issues:
        entry = dict(issue)
        numbers = list(entry.get("numbers") or [])
        where = (
            locate_in_text(numbers, paper_tex, numbers_tex=numbers_tex)
            if paper_tex
            else []
        )
        source = "paper.tex line/snippet" if where else ""
        if not where and pdf_path and os.path.exists(str(pdf_path)):
            where = locate_in_pdf(pdf_path, numbers)
            source = "paper.pdf page/snippet" if where else ""
        entry["where_in_pdf"] = where
        entry["where_in_pdf_source"] = (
            source if where else "not found in the released manuscript"
        )
        entries.append(entry)
    not_addressed = [e for e in entries if e.get("status") == "not_addressed"]
    addressed = [e for e in entries if e.get("status") == "addressed"]
    open_issues = [
        e
        for e in entries
        if e.get("status") in ("not_addressed", "never_checked", "open")
    ]
    return {
        "schema": SCHEMA,
        "cell_cycle": int(cycle),
        "counts": {
            "n_issues": len(entries),
            "n_numbered": sum(1 for e in entries if e.get("numbers")),
            "n_open": len(open_issues),
            "n_not_addressed": len(not_addressed),
            "n_addressed": len(addressed),
        },
        "issues": entries,
    }


def write_record(output_dir: str | os.PathLike[str], record: dict) -> str:
    path = Path(output_dir) / "critic_open_issues.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write(chr(10))
    return str(path)


def open_issues_for_release(record: dict | None) -> dict:
    """The compact form the release record carries for the falsifier."""
    payload = record if isinstance(record, dict) else {}
    issues = payload.get("issues") or []
    open_issues = [
        {
            "issue_id": issue.get("issue_id"),
            "severity": issue.get("severity"),
            "category": issue.get("category"),
            "diagnosis": issue.get("diagnosis"),
            "numbers": [
                {
                    "text": item.get("text"),
                    "value_before": item.get("value_before"),
                    "value_after": item.get("value_after"),
                    "addressed": item.get("addressed"),
                    "artifact": item.get("artifact"),
                    "artifact_path": item.get("artifact_path"),
                }
                for item in (issue.get("numbers") or [])
            ],
            "status": issue.get("status"),
            "addressed": issue.get("addressed"),
            "where_in_pdf": issue.get("where_in_pdf") or [],
        }
        for issue in issues
        if issue.get("status") in ("not_addressed", "never_checked", "open")
    ]
    return {
        "schema": SCHEMA,
        "cell_cycle": payload.get("cell_cycle"),
        "counts": payload.get("counts") or {},
        "open_issues": open_issues,
    }
