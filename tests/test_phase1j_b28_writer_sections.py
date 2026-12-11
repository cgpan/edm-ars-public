"""Batch 28: the Writer is not told to state the limitations twice.

The sectionwise Writer gets one instruction per section. Until this batch the
Discussion was told "State the implications, then the limitations, then what
future work should do. Use those words." and the section after it was told
"State the limitations explicitly, then what future work should do." In 56 of
the 60 recorded Phase 1j runs the Discussion carried a Limitations subsection,
and the assembler then merged the two passages.

These tests drive the real prompt builder (no model call) and read the prompts.
The last one reads a skill's file; it does not compose the system prompt the
skill travels in.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agents.writer import Writer
from src.journal_format import check_journal_format
from src.venues import load_venue

NL = chr(10)
BS = chr(92)
ROOT = Path(__file__).resolve().parents[1]

OLD_DISCUSSION = (
    "State the implications, then the limitations, then what future "
    "work should do. Use those words."
)
OLD_LIMITATIONS = "State the limitations explicitly, then what future work should do."
# The two new instructions, word for word. They are what an agent is told, so
# a change of one word of either fails a test here.
NEW_DISCUSSION = (
    "Interpret the findings and state their implications (use that word), "
    "with the scope each claim needs. The paper's limitations and its "
    "future work are written in their own section, which follows this "
    "one: do not list them here, and write no subsection for them under "
    "any name."
)
ONE_HEADING = (
    " Write this section as paragraphs under its one heading, with no "
    "subsection headings: a second heading that names limitations, future "
    "work, further work or next steps is a format error."
)
NUMBERS_RULE = " Report every number as " + BS + "val{<key>}"


def _writer_stub() -> Writer:
    writer = object.__new__(Writer)
    writer.agent_name = "Writer"
    writer.ctx = SimpleNamespace(
        log=[], unknown_key_rewrites=0, deleted_sentences=[], output_dir="/nonexistent"
    )
    writer.config = {"writer": {}}
    writer._code_sentences = {}
    return writer


def _plan(profile) -> list[str]:
    return [name for name, _ in Writer._journal_sections(_writer_stub(), profile)]


def _prompts(profile, empty_first_reply_for: str = "") -> list[str]:
    """Every prompt the sectionwise builder sends for this venue, in order."""
    writer = _writer_stub()
    front = BS + "title{T}" + BS + "begin{abstract}A short abstract." + BS + "end{abstract}"
    replies = [front]
    for name in _plan(profile):
        if name == empty_first_reply_for:
            replies.append("")
        replies.append(
            BS + "section{" + name + "}" + NL + "Text of " + name + "." + NL + "SUMMARY: covered."
        )
    replies.append("@article{x}")
    prompts: list[str] = []
    responses = iter(replies)

    def capture(message, **kwargs):
        prompts.append(str(message))
        return next(responses)

    writer._call_llm_recovering = capture
    writer._run_journal_sectionwise("## SHARED", "", profile=profile, numbers_block="## Verified numbers")
    return prompts


def _section_prompt(prompts: list[str], name: str, retry: bool = False) -> str:
    marker = "Write ONLY the " + BS + "section{" + name + "}"
    task = "## TASK (one section only, retry)" if retry else "## TASK (one section only)" + NL
    return next(prompt for prompt in prompts if marker in prompt and task in prompt)


def test_the_two_new_instructions_are_these_words() -> None:
    assert Writer.DISCUSSION_WITH_OWN_LIMITATIONS == NEW_DISCUSSION
    assert Writer.LIMITATIONS_ONE_HEADING == ONE_HEADING


def test_the_venue_plan_has_a_limitations_section_after_the_discussion() -> None:
    plan = _plan(load_venue("AERA_OPEN"))
    assert "Discussion" in plan
    later = plan[plan.index("Discussion") + 1:]
    assert later == ["Limitations and Future Work"], plan


def test_the_discussion_is_not_asked_for_the_limitations_a_second_time() -> None:
    discussion = _section_prompt(_prompts(load_venue("AERA_OPEN")), "Discussion")
    assert (
        "(subsections allowed). " + NEW_DISCUSSION + NUMBERS_RULE
    ) in discussion
    assert OLD_DISCUSSION not in discussion
    assert "do not list them here" in discussion
    assert "write no subsection for them under any name" in discussion
    # The journal-format check still asks the Discussion for implications.
    assert "implications" in discussion.split("## TASK (one section only)")[1]


def test_the_limitations_section_is_asked_for_both_under_one_heading() -> None:
    prompt = _section_prompt(_prompts(load_venue("AERA_OPEN")), "Limitations and Future Work")
    assert (
        "words. " + OLD_LIMITATIONS + ONE_HEADING + NUMBERS_RULE
    ) in prompt
    # The section is told to write no subsection headings, so the task no
    # longer says in the same breath that subsections are allowed.
    assert "(subsections allowed)" not in prompt
    assert "with no subsection headings" in prompt
    assert OLD_DISCUSSION not in prompt


def test_every_other_section_of_the_plan_keeps_its_instruction() -> None:
    profile = load_venue("AERA_OPEN")
    prompts = _prompts(profile)
    changed = {"Discussion", "Limitations and Future Work"}
    others = [name for name in _plan(profile) if name not in changed]
    assert len(others) == 5, others
    for name in others:
        expected = next(
            (
                text
                for key, text in Writer.JOURNAL_SECTION_REQUIREMENTS.items()
                if key in name.lower()
            ),
            "",
        )
        assert (
            "(subsections allowed). " + expected + NUMBERS_RULE
        ) in _section_prompt(prompts, name), name


def test_the_retry_prompt_carries_the_same_instruction() -> None:
    prompts = _prompts(load_venue("AERA_OPEN"), empty_first_reply_for="Discussion")
    retry = _section_prompt(prompts, "Discussion", retry=True)
    assert retry.rstrip().endswith(NEW_DISCUSSION)
    assert OLD_DISCUSSION not in retry


@pytest.mark.parametrize("venue", ["JEDM", "JLA", "EDM"])
def test_a_plan_whose_section_names_limitations_alone_is_not_changed(venue: str) -> None:
    """These plans end "Discussion", "Limitations". No title names future work.

    The format check then still asks the Discussion for future work, so the
    Discussion keeps its old instruction, and the Limitations section keeps
    its own with nothing added. They still ask for the future work twice;
    batch 28 leaves that as it is.
    """
    profile = load_venue(venue)
    plan = _plan(profile)
    if "Discussion" not in plan or "Limitations" not in plan:
        pytest.skip("the venue's plan is not the sectionwise journal plan")
    prompts = _prompts(profile)
    discussion = _section_prompt(prompts, "Discussion")
    limitations = _section_prompt(prompts, "Limitations")
    assert "(subsections allowed). " + OLD_DISCUSSION + NUMBERS_RULE in discussion
    assert "(subsections allowed). " + OLD_LIMITATIONS + NUMBERS_RULE in limitations
    assert NEW_DISCUSSION not in discussion
    assert ONE_HEADING not in limitations


def test_which_plans_change_the_discussion() -> None:
    writer = _writer_stub()
    new, old = NEW_DISCUSSION, OLD_DISCUSSION
    # No plan; no such section; the section before the Discussion; limitations alone.
    assert writer._section_requirement("Discussion") == old
    assert writer._section_requirement("Discussion", ["Results", "Discussion"]) == old
    assert writer._section_requirement("Discussion", ["Limitations and Future Work", "Discussion"]) == old
    assert writer._section_requirement("Discussion", ["Discussion", "Limitations"]) == old
    # One later section names both, or two later sections name one each.
    assert writer._section_requirement("Discussion", ["Discussion", "Limitations and Future Work"]) == new
    assert writer._section_requirement("Discussion", ["Discussion", "Limitations", "Future Directions"]) == new
    # A section that is itself the Discussion and the Limitations.
    name = "Discussion and Limitations"
    assert writer._section_requirement(name, ["Results", name, "Limitations and Future Work"]) == old


def test_the_limitations_instruction_depends_on_the_sections_own_name() -> None:
    writer = _writer_stub()
    both = OLD_LIMITATIONS + ONE_HEADING
    assert writer._section_requirement("Limitations and Future Work") == both
    assert writer._section_requirement("Limitations and Future Directions", ["Discussion"]) == both
    assert writer._section_requirement("Limitations") == OLD_LIMITATIONS
    assert writer._section_requirement("Limitations", ["Discussion", "Limitations"]) == OLD_LIMITATIONS


def _paper(closing_title: str) -> str:
    body = (
        BS + "documentclass{apa7}" + NL + BS + "begin{document}" + NL
        + BS + "section{Introduction}" + NL + "The study asks one question." + NL + NL
        + BS + "section{Method}" + NL + "The sample is one cohort." + NL + NL
        + BS + "section{Results}" + NL + "The estimate is small." + NL + NL
        + BS + "section{Discussion}" + NL
        + "The implications for practice are narrow." + NL + NL
    )
    if closing_title:
        body += (
            BS + "section{" + closing_title + "}" + NL
            + "The sample is one cohort. A second cohort would test the result." + NL + NL
        )
    return body + BS + "end{document}" + NL


def test_the_format_check_asks_of_a_discussion_what_no_top_level_title_names() -> None:
    """The instruction and the check ask for the same thing, plan by plan.

    A Discussion written under the new instruction states implications and
    nothing else. The format check (advisory; it reads top-level titles) must
    not then report that the Discussion states no limitations or no future
    work. With a closing section titled "Limitations" alone it does report
    the missing future work, which is why such a plan keeps the old
    instruction.
    """
    def codes(tex: str) -> set[str]:
        return {finding.code for finding in check_journal_format(tex).findings}

    both = codes(_paper("Limitations and Future Work"))
    alone = codes(_paper("Limitations"))
    none = codes(_paper(""))
    assert "JF_DISCUSSION_NO_LIMITATIONS" not in both
    assert "JF_DISCUSSION_NO_FUTURE_WORK" not in both
    assert "JF_DISCUSSION_NO_IMPLICATIONS" not in both
    assert "JF_DISCUSSION_NO_LIMITATIONS" not in alone
    assert "JF_DISCUSSION_NO_FUTURE_WORK" in alone
    assert "JF_DISCUSSION_NO_LIMITATIONS" in none
    assert "JF_DISCUSSION_NO_FUTURE_WORK" in none


def test_the_prediction_skill_does_not_put_the_limitations_in_the_discussion() -> None:
    """A mandatory skill of prediction runs said, under "Discussion", to address each limitation.

    It stands in the system prompt of every Writer call of a prediction run,
    so it would have contradicted the Discussion's new instruction. This test
    reads the skill's file only.
    """
    text = (
        ROOT / "skills" / "writing" / "paper-section-content-prediction" / "SKILL.md"
    ).read_text(encoding="utf-8")
    start = text.index("## Discussion")
    block = text[start: text.index("## ", start + 3)]
    flat = " ".join(block.split())
    assert "Address each limitation" not in flat
    assert "and future work are stated where the section's task puts them" in flat
    assert (
        "Where no task says, they go in the paper's own Limitations section "
        "if it has one, otherwise in the Discussion."
    ) in flat
    assert "- Future work must be concrete and never generic. -" in flat
