"""run_outcome.md: one page a person can read about how a run ended.

Phase 1j batch 27. A run that releases a paper leaves paper.pdf; a run whose
paper is blocked leaves unresolved_issues.md; a run that stops before a paper
is written left only run_status.json, a checkpoint and a log. Whoever asked the
question then had to read JSON to learn that it was not answered, and why.

The entry point writes this page when the pipeline returns, when it raises and
when a start is refused for missing raw data in a folder that holds no status
of an earlier run. No page is written for a run that is killed from outside (a
timeout, a signal that cannot be caught), for a start that is refused for its
dataset or its spec or that fails while the pipeline object is being built
(all of which come before the run folder is this run's), for a refused start
in a folder with an earlier status, or for a caller that drives the
Orchestrator without src.main.

A known limit: a folder that is started again in place, without --resume,
keeps the earlier run's run_status.json when the new run ends before its own
release decision. The outcome named here does not rest on that file alone (the
run's own stages and final state decide it), but the reason, the signals and
the wording of a blocked paper are read from it.

The page states which of five things happened: a paper was released; a paper
was written and is not released; the run stopped before a paper was written;
the records disagree about a release; or the start was refused and nothing
ran. The facts on it
(the question, the reasons, the signals, the errors, the stages, the files)
are read from the run's records; the sentences around them are fixed text
chosen by those records. It calls no model, decides nothing and changes no
other file.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

OUTCOME_FILE = "run_outcome.md"

#: The kinds of study the pipeline runs, in a reader's words.
STUDY_KINDS = {
    "prediction": "a prediction study",
    "causal_soo": "a causal comparison from observed data (selection on observables)",
    "causal_itr": "a study of a treatment-assignment rule",
    "causal_did": "a difference-in-differences study",
    "psychometrics": "a measurement study of a scale",
}

RELEASED = "released"
WRITTEN_NOT_RELEASED = "written_not_released"
STOPPED = "stopped_before_a_paper"
RECORDS_DISAGREE = "records_disagree"
REFUSED = "start_refused"

_HEADLINES = {
    RELEASED: "A paper was released.",
    WRITTEN_NOT_RELEASED: "A paper was written and is not released.",
    STOPPED: "The run stopped before a paper was written.",
    RECORDS_DISAGREE: "The run's records disagree about whether a paper was released.",
    REFUSED: "This start was refused; nothing ran.",
}

#: The final state of a run that released its paper (all 36 released runs on
#: record end in it). Any other known final state beside a status that says
#: "released" is a disagreement of the records.
_RELEASED_STATE = "COMPLETED"
#: Final states the page names as the run's ending when no status names one.
_NOT_RELEASED_STATES = ("ABORTED", "INCOMPLETE")

#: How many of a run's errors the page shows. The cause of a stop is among the
#: last errors a run records (its first are often retried network calls).
_ERRORS_SHOWN = 5


def _read_json(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _one_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def state_text(state: Any) -> str:
    """'ABORTED' for the state, whether it comes as an Enum member or a string."""
    if state is None:
        return ""
    value = getattr(state, "value", None)
    if isinstance(value, str) and value:
        return value
    return str(state).rsplit(".", 1)[-1].strip()


def _question(spec: Optional[dict[str, Any]], user_prompt: Optional[str]) -> str:
    spec = _mapping(spec)
    for key in ("research_question", "question", "title"):
        value = spec.get(key)
        if isinstance(value, str) and value.strip():
            return _one_line(value)
        if isinstance(value, dict):
            for inner in ("text", "question", "primary"):
                if isinstance(value.get(inner), str) and value[inner].strip():
                    return _one_line(value[inner])
    if user_prompt and str(user_prompt).strip():
        return _one_line(user_prompt)
    return ""


def _has(output_dir: str, name: str) -> bool:
    return os.path.exists(os.path.join(output_dir, name))


def _has_pdf(output_dir: str) -> bool:
    return _has(output_dir, "paper.pdf") or _has(output_dir, "paper_draft_unresolved.pdf")


def release_decided(status: Optional[dict[str, Any]]) -> bool:
    """True when the status is the release decision's own record.

    A status written by the terminal writer or the run guard (they mark
    themselves with ``status_written_by``) records how a run ended, not what
    the release checks found.
    """
    status = _mapping(status)
    return bool(status) and not status.get("status_written_by") and isinstance(status.get("released"), bool)


def classify_outcome(
    output_dir: str,
    status: Optional[dict[str, Any]],
    completed_stages: Optional[Iterable[Any]] = None,
    final_state: Any = None,
    refused: bool = False,
) -> str:
    """Which of the five things happened.

    - REFUSED: the caller says the start was refused. Nothing ran, so the
      folder's files (which can be an earlier run's) decide nothing.
    - RELEASED: the status says released, paper.pdf is in the folder, and the
      final state, when the caller knows it, is COMPLETED.
    - RECORDS_DISAGREE: the status says released and one of the other two
      does not hold. A status file is not rewritten by a run that ends before
      its release decision, so a folder that is started again can carry the
      status of an earlier run.
    - WRITTEN_NOT_RELEASED: this run reached WRITING and a PDF or a paper.tex
      is in the folder.
    - STOPPED: everything else.

    Whether the run reached WRITING is read from the run's own list of
    completed stages when the caller gives one: a paper file or a status of
    an earlier run in the same folder then decides nothing. Without that list
    (a folder read afterwards) the status's ``stage_reached`` decides, and
    without that a PDF in the folder does.
    """
    if refused:
        return REFUSED
    status = _mapping(status)
    state = state_text(final_state)
    if status.get("released") is True:
        if (state and state != _RELEASED_STATE) or not _has(output_dir, "paper.pdf"):
            return RECORDS_DISAGREE
        return RELEASED
    stage = str(_mapping(status.get("analysis")).get("stage_reached") or "")
    if completed_stages is not None:
        wrote = "WRITING" in {state_text(item) for item in completed_stages}
    elif stage:
        wrote = stage == "WRITING"
    else:
        wrote = _has_pdf(output_dir)
    if wrote and (_has_pdf(output_dir) or _has(output_dir, "paper.tex")):
        return WRITTEN_NOT_RELEASED
    return STOPPED


def _signals(status: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in _sequence(_mapping(status.get("release")).get("signals")) if isinstance(item, dict)]


def _signal_lines(status: dict[str, Any], blocking: bool) -> list[str]:
    lines: list[str] = []
    for signal in _signals(status):
        if bool(signal.get("blocking")) is not blocking:
            continue
        text = _one_line(signal.get("text") or signal.get("code"))
        code = str(signal.get("code") or "").strip()
        lines.append("- " + text + (" (`" + code + "`)" if code else ""))
    return lines


def primary_analysis_failed(status: Optional[dict[str, Any]]) -> bool:
    """True when the run's own record says its main analysis gave no estimate."""
    status = _mapping(status)
    if _mapping(status.get("analysis")).get("primary_analysis_failed") is True:
        return True
    return any(
        str(signal.get("code") or "") == "primary_analysis_failed" and bool(signal.get("blocking"))
        for signal in _signals(status)
    )


def _draft_file_sentence(output_dir: str) -> str:
    if _has(output_dir, "paper_draft_unresolved.pdf"):
        return "The draft is `paper_draft_unresolved.pdf` in this folder."
    if _has(output_dir, "paper.pdf"):
        return "The draft is `paper.pdf` in this folder; it is a draft, not a paper."
    return "No PDF was produced; `paper.tex` in this folder is the draft's source."


def build_run_outcome(
    output_dir: str,
    *,
    final_state: Any = None,
    completed_stages: Optional[Iterable[Any]] = None,
    dataset: Optional[str] = None,
    task_type: Optional[str] = None,
    research_spec: Optional[dict[str, Any]] = None,
    user_prompt: Optional[str] = None,
    errors: Optional[Iterable[Any]] = None,
    stop_reason: Optional[str] = None,
    refused: Optional[str] = None,
    now: Optional[datetime] = None,
) -> str:
    """The page's text: fixed sentences chosen by, and filled from, the run's records.

    ``refused`` is the entry point's own message when it refused the start;
    the page then says that nothing ran and classes nothing by the folder.
    """
    status = _mapping(_read_json(os.path.join(output_dir, "run_status.json")))
    spec = _mapping(research_spec) or _mapping(_read_json(os.path.join(output_dir, "research_spec.json")))
    stages = [state_text(stage) for stage in (completed_stages or []) if state_text(stage)]
    state = state_text(final_state)
    outcome = classify_outcome(
        output_dir,
        status,
        None if completed_stages is None else stages,
        state,
        refused=bool(refused and str(refused).strip()),
    )
    kind = str(task_type or spec.get("task_type") or "").strip()
    data = str(dataset or spec.get("dataset") or "").strip()
    question = _question(spec, user_prompt)
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    reason = _one_line(status.get("reason")) or _one_line(stop_reason)

    lines = [
        "# What this run did",
        "",
        "Written " + stamp + " from the run's own records. No model wrote this page.",
        "",
        "- **The question:** " + (question or "none was recorded (the run ended before a question was fixed)"),
        "- **The data:** " + (data or "not recorded"),
        "- **The kind of study:** " + (STUDY_KINDS.get(kind, kind) or "not recorded"),
        "",
        "## " + _HEADLINES[outcome],
        "",
    ]

    if outcome == RELEASED:
        lines.append("The paper is `paper.pdf` in this folder.")
        notes = _signal_lines(status, blocking=False)
        if notes:
            lines += [
                "",
                "The release decision recorded these points. None of them blocks a "
                "release; each is something a reader of the paper may want checked:",
                "",
                *notes,
            ]
    elif outcome == REFUSED:
        lines.append(_one_line(refused))
        if _has_pdf(output_dir) or _has(output_dir, "paper.tex"):
            lines += [
                "",
                "Paper files from before this start are in this folder. They are not from this start.",
            ]
    elif outcome == RECORDS_DISAGREE:
        lines.append(
            "`run_status.json` in this folder says a paper was released. "
            + (
                "The run that just ended finished in the state " + state + ". "
                if state and state != _RELEASED_STATE
                else ""
            )
            + ("There is no `paper.pdf` in this folder. " if not _has(output_dir, "paper.pdf") else "")
            + "The status file may be from an earlier run in the same folder. Until "
            "someone has looked, treat this folder as holding no released paper."
        )
    elif outcome == WRITTEN_NOT_RELEASED:
        decided = release_decided(status)
        if primary_analysis_failed(status):
            lines.append(
                "The run could not answer its question: its main analysis produced "
                "no estimate. A draft was written around what did run. It does not "
                "report the result the question asks for."
            )
        elif not decided:
            lines.append(
                "The run ended before it finished checking its paper, so no "
                "release decision was made. What is in this folder is an unchecked draft."
            )
        else:
            lines.append(
                "The question has a draft answer, and the draft did not pass the "
                "checks a paper must pass to be released."
            )
        lines.append(_draft_file_sentence(output_dir))
        blockers = _signal_lines(status, blocking=True)
        lines += ["", "**What blocks it:**" if decided else "**What stopped it:**", ""]
        lines += blockers or ["- " + (reason or "the run recorded no reason")]
    else:
        lines.append("The question was not answered.")
        if _has_pdf(output_dir) or _has(output_dir, "paper.tex"):
            # The stages say only that the writing stage did not finish. The Writer
            # puts paper.tex on disk before its compile-and-repair loop, so a stop
            # inside that stage leaves this run's own draft; a folder started again
            # leaves an earlier run's. The page cannot tell which and claims neither.
            lines.append(
                "A paper file is in this folder, but this run did not finish its "
                "writing stage. The file is this run's unfinished draft, or it was "
                "left by an earlier run in the same folder."
            )
        else:
            lines.append("No paper and no draft came out of this run.")
        lines += ["", "**What stopped it:** " + (reason or "the run recorded no reason")]
        terminal = state_text(status.get("terminal_state")) or (state if state in _NOT_RELEASED_STATES else "")
        if terminal:
            lines += ["", "The run ended in the state " + terminal + "."]

    seen: list[str] = []
    for item in _sequence(status.get("errors")) + list(errors or []):
        text = _one_line(item)
        if text and text not in seen:
            seen.append(text)
    if seen:
        shown = seen[-_ERRORS_SHOWN:]
        lines += [
            "",
            "**Errors the run recorded** (the last " + str(len(shown)) + " of " + str(len(seen)) + "):",
            "",
        ]
        lines += ["- " + text for text in shown]

    lines += ["", "## How far it got", ""]
    lines.append("- Stages completed: " + (", ".join(stages) if stages else "none recorded"))
    if state:
        lines.append("- Final state: " + state)

    pdf_label = {
        RELEASED: "the paper",
        WRITTEN_NOT_RELEASED: "the draft, as compiled",
        STOPPED: "a PDF this run did not finish; its own unfinished draft or an earlier run's",
        RECORDS_DISAGREE: "a PDF; whether it is a released paper is what the records disagree about",
        REFUSED: "a PDF from before this start",
    }[outcome]
    issues_label = (
        "the open issues of the draft"
        if outcome == WRITTEN_NOT_RELEASED
        else "what the run recorded as unresolved"
    )
    files = [
        ("paper.pdf", pdf_label),
        ("paper_draft_unresolved.pdf", "the draft of a paper that was not released"),
    ]
    if not _has_pdf(output_dir):
        files.append(("paper.tex", "the source of whatever was written"))
    files += [
        ("unresolved_issues.md", issues_label),
        ("review_packet.md", "what the run's own reviewer said"),
        ("run_status.json", "the release decision and every signal it saw"),
        ("pipeline.log", "the run's log"),
    ]
    lines += ["", "## Where to look", ""]
    listed = ["- `" + name + "`: " + what for name, what in files if _has(output_dir, name)]
    lines += listed or ["- none of the files this page describes is in the folder"]
    return "\n".join(lines).rstrip() + "\n"


def write_run_outcome(output_dir: str, **kwargs: Any) -> Optional[str]:
    """Write run_outcome.md into the run's folder; return its path, or None.

    Never raises: the page reports a run, it is not part of what the run did.
    The caller says so when None comes back.
    """
    try:
        if not output_dir or not os.path.isdir(output_dir):
            return None
        text = build_run_outcome(output_dir, **kwargs)
        path = os.path.join(output_dir, OUTCOME_FILE)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path
    except Exception:  # noqa: BLE001 - a report never changes a run's result
        return None
