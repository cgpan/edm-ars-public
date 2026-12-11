r"""Phase 1g section 7.2 I36: the error-text sanitizer, anchored to tool spans.

The Phase 1e sanitizer carried the rule

    \b(?:error|exception)\s*:\s*[^.;\n]*   ->  "an error"

un-anchored.  It fired on ordinary prose twice in the Phase 1f corpus:

* "The decision rule is stated verbatim and applied without exception: a step
  holds if and only if $\Delta\text{CFI} \geq -.01$ ..." -> the math and the
  rest of the clause were deleted, leaving unbalanced $ and a LaTeX error;
* "The baseline descriptive table is the one exception: because the analytic
  input retains ... standard errors." -> "The baseline descriptive table is
  the one an error."

The rule exists for one thing only: a runtime message (an R/Python/sandbox
error string) that must never reach the reader.  This module applies it only
inside a tool-error span: a sentence whose subject is a tool/script/command/
sandbox/execution/analysis/estimator and whose verb reports what it returned or
raised.  A comment line is never touched.  Outside such a span the text is
returned byte-for-byte unchanged.

Public API:
    sanitise_runtime_error_spans(tex) -> (tex, n_replaced)
"""

from __future__ import annotations

import re
from typing import Any

#: The tool that reports the failure and the verb that reports it.  The cue
#: must sit in the same sentence as the "error:"/"exception:" token; that is
#: what anchors the rule to a tool-error span.
_TOOL_NOUN = (
    r"(?:tool|script|command|sandbox|execution|runtime|analysis|estimator|"
    r"code|program|cell|step|package|module|library|stderr|stdout|"
    r"r|python|stata|irb|julia|matlab|docker|container)"
)
_CUE_VERB = (
    r"(?:returned|raised|threw|reported|printed|echoed|exited\s+with|"
    r"stopped\s+with|failed\s+with|failed\s+on|ended\s+with|emitted)"
)

#: A span such as "The R script returned an error: there is no package called
#: 'dowhy'."  The message runs to the sentence end; the whole message is
#: replaced by "an error" because a runtime message is never reader prose.
_TOOL_ERROR_SPAN = re.compile(
    r"(?P<cue>(?i:\b(?:the\s+|a\s+|an\s+)?"
    + _TOOL_NOUN
    + r"\b[^.!?\n]{0,120}?\b"
    + _CUE_VERB
    + r"\s+(?:with\s+)?)"
    + r")(?P<article>(?i:an?\s+))?(?P<kind>(?i:error|exception))\s*:\s*"
    r"(?P<message>[^\n]*?)"
    r"(?=(?:\.\s+[A-Z])|\.?$|\n)",
    re.MULTILINE,
)

#: A traceback is a tool report too, but only when a tool cue names its source
#: on the same line; a Traceback sentence alone is never reader prose either,
#: and an analysis sentence that merely quotes one is still a tool report.
_TRACEBACK = re.compile(
    r"(?i:\b(?:" + _TOOL_NOUN + r")\b[^\n]{0,160}?)"
    r"Traceback\s*\(most\s+recent\s+call\s+last\)[^\n]*"
)

#: The reader-facing statement the sanitizer leaves behind.
_REPLACEMENT = "an error"


def _comment_spans(tex: str) -> list[tuple[int, int]]:
    r"""Byte spans of LaTeX comment lines (\% to end of line), newline kept."""
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"(?m)(?<!\\)%[^\n]*", tex):
        spans.append((match.start(), match.end()))
    return spans


def _inside(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def sanitise_runtime_error_spans(tex: str) -> tuple[str, int]:
    """Replace runtime error messages inside tool-error spans; leave all else.

    Returns (text, n_replaced).  The two Phase 1f sentences, and every
    released 1f paper, are byte-identical before and after.
    """
    if not tex:
        return tex, 0
    comments = _comment_spans(tex)
    replaced = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal replaced
        if _inside(match.start(), comments):
            return match.group(0)
        replaced += 1
        cue = match.group("cue")
        # Keep the cue ("The R script returned") and state the failure without
        # repeating the runtime message.  End the sentence when the original
        # message ended one (a period/newline follows the match).
        following = tex[match.end(): match.end() + 1]
        ending = ""
        if following and following not in ".!?\n" and not following.isspace():
            ending = ""
        elif not following or following.isspace():
            ending = "."
        return cue + _REPLACEMENT + ending

    text = _TOOL_ERROR_SPAN.sub(_sub, tex)

    def _sub_traceback(match: re.Match[str]) -> str:
        nonlocal replaced
        if _inside(match.start(), comments):
            return match.group(0)
        replaced += 1
        return re.sub(r"(?i)Traceback\s*\(most\s+recent\s+call\s+last\)[^\n]*",
                      "a runtime failure", match.group(0))

    text = _TRACEBACK.sub(_sub_traceback, text)
    return text, replaced


def describe() -> dict[str, Any]:
    """Machine-readable description for the release evidence."""
    return {
        "rule": "runtime error/exception messages only inside a tool-error span",
        "anchors": {
            "tool_noun": _TOOL_NOUN,
            "cue_verb": _CUE_VERB,
            "comment_lines": "never rewritten",
        },
        "replacement": _REPLACEMENT,
    }
