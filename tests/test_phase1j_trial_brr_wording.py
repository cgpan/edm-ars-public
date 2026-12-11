"""The fix trial (2026-11-10), wording change 7: the BRR descriptives are not "Table 1".

Owner-approved with the trial's batch 1. Every HSLS run computes weighted
population descriptives with BRR standard errors and saves them as
results['table1_brr']. No display builder reads that block, so no table of the
paper prints it; a causal paper's Table 1 is its balance table. But the
payload's "declaration" said "Table 1 reports weighted population descriptives
with BRR ..." and the Analyst's prompt headed the block "TABLE 1 WITH BRR
STANDARD ERRORS". Both causal papers released in round 2 then wrote that
Table 1 uses BRR replicate weights, and the falsifier called it an error three
times.

The declaration and the prompt block now say what the block is and that no
table prints it. The function name and the results key are unchanged: other
code reads them (the national-claim check among them).
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import figure_contract, tables  # noqa: E402
from src.agents.analyst import Analyst  # noqa: E402
from src.analysis_helpers import table1_brr  # noqa: E402

TABLE_ONE = re.compile(r"(?i)\btable[\s~]*1\b")


def _payload() -> dict:
    rng = np.random.default_rng(3)
    n = 60
    frame = pd.DataFrame({
        "X1SES": rng.normal(size=n),
        "X1SEX": rng.choice(["Female", "Male"], size=n),
        "W1STUDENT": rng.uniform(50.0, 150.0, size=n),
    })
    replicates = []
    for index in range(1, 7):
        name = "W1STUDENT%03d" % index
        frame[name] = frame["W1STUDENT"] * rng.choice([0.5, 1.5], size=n)
        replicates.append(name)
    return table1_brr(
        frame, ["X1SES", "X1SEX"], weight_col="W1STUDENT",
        replicate_columns=replicates,
    )


def _analyst_block(task_type: str, tmp_path: Path) -> str:
    """The BRR block of the Analyst's message, from its heading to the next item."""
    fake = SimpleNamespace(
        ctx=SimpleNamespace(output_dir=str(tmp_path)),
        config={"pipeline": {"mlp_enabled": True}, "class_imbalance": {}},
        MAX_RETRIES=3,
    )
    message = Analyst._build_user_message_impl(
        fake, {}, {"outcome_variable": "X4EVRATNDCLG", "task_type": task_type}, None
    )
    start = message.index("BRR STANDARD ERRORS")
    start = message.rindex("\n", 0, start) + 1
    end = message.index("- smote_random_state", start)
    return message[start:end]


def test_the_declaration_says_what_the_block_is_and_names_no_table() -> None:
    declaration = _payload()["declaration"]
    assert TABLE_ONE.search(declaration) is None
    assert "Weighted population descriptives" in declaration
    assert "BRR design-based standard errors" in declaration
    assert "no table of the paper prints them" in declaration


def test_the_record_itself_is_unchanged() -> None:
    payload = _payload()
    assert payload["table"] == "table1_brr"  # the key other code reads
    assert payload["method"] == "BRR"
    assert payload["n_replicate_columns"] == 6
    assert {row["variable"] for row in payload["rows"]} == {"X1SES", "X1SEX"}
    assert all(row["se"] >= 0 for row in payload["rows"])


def test_no_display_builder_prints_the_block() -> None:
    """What the declaration says is true: if a builder starts to print these
    rows, this fails and the declaration and the prompt must change with it."""
    assert "table1_brr" not in inspect.getsource(tables)
    assert "table1_brr" not in inspect.getsource(figure_contract)


@pytest.mark.parametrize("task_type", ["causal_soo", "causal_itr", "prediction"])
def test_the_analyst_is_not_told_that_the_block_is_table_1(
    task_type: str, tmp_path: Path,
) -> None:
    block = _analyst_block(task_type, tmp_path)
    assert block.startswith(
        "WEIGHTED DESCRIPTIVES WITH BRR STANDARD ERRORS (section 6/Q30; every HSLS spec):"
    )
    assert "Compute every weighted population descriptor with" in block
    assert "analysis_helpers.table1_brr(frame, variables, weight_col=...," in block
    assert "save results['table1_brr'] = the payload." in block
    assert "no table of the paper prints it" in block
    # The one mention of Table 1 left is the instruction not to call it that.
    mentions = TABLE_ONE.findall(block)
    assert len(mentions) == 1
    assert "never call it Table 1 and never write that a table reports it." in block
    # What the block still requires is unchanged.
    assert "State the weight and the replicate family in Methods" in block
    assert "nationally representative" in block


def test_the_old_wording_is_gone_from_the_prompt(tmp_path: Path) -> None:
    block = _analyst_block("causal_soo", tmp_path)
    assert "TABLE 1 WITH BRR" not in block
    assert "Table 1 population descriptor" not in block
