"""2026-11-17: the Analyst's reply is run from the block that is the analysis.

Analyst._extract_code_block took the first python block of a reply. In dev
round 105, ho_pred_college_application, the reply of revision cycle 2 opened
with two short blocks that only looked at the data and then held the whole
analysis; the host ran the first block, found no results.json, and asked for a
repair of that block. The declared primary analysis was lost and the run was
blocked. The shapes below are like that reply's (two short blocks, then one of
some eight hundred lines, then a json block); the recorded ones were 40, 20
and 814 lines. Not its text.

The rule differs from the old one where the first block does not name the
result file and a later one does, and where a later block that names it is
more than twice as long as a first block that names it. Of two blocks of like
length that both name the file the first is run, as it always was: the first
cut of this repair took the last, and its review showed three reply shapes in
which that is worse. They are pinned below.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agents.analyst import Analyst

FENCE = "`" * 3
LOOK_1 = "import pandas as pd\n" + "\n".join("print(df.columns[%d])" % i for i in range(38)) + "\nprint('done')"
LOOK_2 = "import json\n" + "\n".join("print(%d)" % i for i in range(19))
SCRIPT = (
    "import json\nresults = {}\n"
    + "\n".join("results['step_%d'] = %d" % (i, i) for i in range(800))
    + "\nresults['incremental_validity'] = {'delta_auc': 0.03}\n"
    + "with open('results.json', 'w') as handle:\n    json.dump(results, handle)"
)


def _py(code: str) -> str:
    return FENCE + "python\n" + code + "\n" + FENCE + "\n"


def test_round_105s_reply_runs_the_analysis_and_not_the_first_look():
    reply = (
        "Let me inspect the data first.\n" + _py(LOOK_1)
        + "And the column types.\n" + _py(LOOK_2)
        + "Now the full analysis.\n" + _py(SCRIPT)
        + FENCE + "json\n{\"incremental_validity\": {\"delta_auc\": 0.03}}\n" + FENCE + "\n"
    )
    code = Analyst._extract_code_block(reply)
    assert code == SCRIPT
    assert "incremental_validity" in code and "results.json" in code


def test_a_short_look_at_the_written_file_after_the_script_is_not_the_script():
    check = "import json\nprint(sorted(json.load(open('results.json'))))"
    assert Analyst._extract_code_block(_py(SCRIPT) + "A quick check.\n" + _py(check)) == SCRIPT
    assert Analyst._extract_code_block(_py(check) + _py(SCRIPT)) == SCRIPT


def test_of_two_long_blocks_that_name_the_file_the_first_is_run_as_it_always_was():
    # A script and its second part (figures, which sets one more key and writes the file again):
    # the second part alone would fail on names the first defines.
    part_two = "\n".join("results['figure_%d'] = draw(model, %d)" % (i, i) for i in range(500)) + (
        "\nwith open('results.json', 'w') as handle:\n    json.dump(results, handle)")
    assert Analyst._extract_code_block(_py(SCRIPT) + "Now the figures.\n" + _py(part_two)) == SCRIPT
    # A script and a long block that only reads the written file to build tables.
    reader = "import json\nresults = json.load(open('results.json'))\n" + "\n".join(
        "print(results['step_%d'])" % i for i in range(700))
    assert Analyst._extract_code_block(_py(SCRIPT) + "Tables.\n" + _py(reader)) == SCRIPT
    # A script and an alternative "if the first fails".
    alternative = SCRIPT.replace("0.03", "0.04")
    assert Analyst._extract_code_block(_py(SCRIPT) + "If that fails, use this.\n" + _py(alternative)) == SCRIPT


def test_half_as_long_is_counted_in_characters_and_the_boundary_is_inside():
    long_script = "x = 1\n" * 100 + "open('results.json', 'w').write('{}')"
    target = -(-len(long_script) // 2)        # half, rounded up
    filler = target - len("# results.json\n")
    exactly_half = "# results.json\n" + "y" * filler
    assert 2 * len(exactly_half) >= len(long_script)
    assert Analyst._extract_code_block(_py(exactly_half) + _py(long_script)) == exactly_half
    just_under = exactly_half[:-1]
    assert 2 * len(just_under) < len(long_script)
    assert Analyst._extract_code_block(_py(just_under) + _py(long_script)) == long_script


def test_a_reply_of_several_blocks_leaves_one_log_line_saying_which_is_run():
    agent = SimpleNamespace(ctx=SimpleNamespace(log=[]), agent_name="Analyst", _python_blocks=Analyst._python_blocks)
    reply = _py(LOOK_1) + _py(LOOK_2) + _py(SCRIPT)
    code = Analyst._extract_code_block(reply)
    Analyst._log_code_block_choice(agent, reply, code)
    assert len(agent.ctx.log) == 1
    assert agent.ctx.log[0]["agent"] == "Analyst"
    assert agent.ctx.log[0]["message"] == (
        "Analyst reply held 3 python blocks; block 3 (%d lines) is run" % len(SCRIPT.splitlines()))
    # One block: nothing to say.
    Analyst._log_code_block_choice(agent, _py(SCRIPT), SCRIPT)
    assert len(agent.ctx.log) == 1
    # A log line never fails the analysis.
    Analyst._log_code_block_choice(SimpleNamespace(), reply, code)


def test_a_short_script_before_a_reader_more_than_twice_its_length_loses_to_the_reader():
    # The one case in which the rule differs from the old one although the first block names the
    # file (the review's second look). Whole analyses are far too long for this within one reply.
    short_script = "import json\nopen('results.json', 'w').write(json.dumps({'a': 1}))"
    reader = "import json\nresults = json.load(open('results.json'))\n" + "\n".join(
        "print(results.get('k%d'))" % i for i in range(40))
    assert len(reader) > 2 * len(short_script)
    assert Analyst._extract_code_block(_py(short_script) + _py(reader)) == reader


def test_what_is_not_repaired_here():
    # A fence labelled py is not a python block to the host, as before: a look block under
    # "python" followed by the script under "py" still runs the look block.
    reply = _py(LOOK_1) + FENCE + "py\n" + SCRIPT + "\n" + FENCE + "\n"
    assert Analyst._extract_code_block(reply) == LOOK_1


def test_one_block_is_that_block_as_before():
    assert Analyst._extract_code_block("Some prose.\n" + _py("print('hello')") + "More prose.") == "print('hello')"
    assert Analyst._extract_code_block(_py(LOOK_1)) == LOOK_1
    assert Analyst._extract_code_block(_py(SCRIPT)) == SCRIPT


def test_when_no_block_names_the_result_file_the_first_is_taken_as_before():
    assert Analyst._extract_code_block(_py(LOOK_1) + _py(LOOK_2)) == LOOK_1


def test_the_fallbacks_are_what_they_were():
    assert Analyst._extract_code_block(FENCE + "\nx = 1\n" + FENCE) == "x = 1"
    with pytest.raises(ValueError, match="No Python code block"):
        Analyst._extract_code_block("No fences here at all.")
    # A json block alone is not python; the plain-fence fallback does not see a labelled fence.
    with pytest.raises(ValueError, match="No Python code block"):
        Analyst._extract_code_block(FENCE + "json\n{}\n" + FENCE)
