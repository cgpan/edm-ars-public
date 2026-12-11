"""Batch 30: the Data Engineer is told the treatment rule once, and nothing contradicts it.

The host now counts who has a treatment value and holds the data stage's
files to the count. A count alone would send every run back once: the texts
the data stage is given told it the opposite. A mandatory skill listed -1 and
-4 to -9 as reserved codes "for all numeric variables" and replaced them over
the whole frame (30 of the 47 recorded data codes that hold the self-efficacy
scale carry that list; it empties the real value -1.00). The median-split
recipe compared the column with its median before any row was dropped. The
missingness skill's own example imputed the treatment variable. And the retry
sentence said to impute every remaining column.

These tests pin the rule where the data stage reads it, with the host's own
numbers, and that the contradicting texts are gone.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]

FACTS = {
    "schema": "treatment-facts/1",
    "countable": True,
    "treatment_variable": "X1MTHEFF",
    "source_column": "X1MTHEFF",
    "outcome_variable": "X4EVRATNDCLG",
    "n_with_outcome": 17335,
    "n_with_outcome_and_treatment_value": 14042,
    "n_with_outcome_no_treatment_value": 3293,
    "no_treatment_value_by_reason": [
        {"code": "-9", "n": 391, "label": "no response on the scale"},
        {"code": "-8", "n": 1426, "label": "no response on the scale"},
        {"code": "-7", "n": 1476, "label": "not taking a mathematics course in fall 2009"},
    ],
    "arms": {
        "known": True,
        "rule": "median_split_binary: 1 where the value is at or above the median, 0 below",
        "median": 0.1,
        "n_treated": 8247,
        "n_control": 5795,
        "n_on_the_median": 3524,
    },
}


def test_the_rule_is_said_with_the_hosts_own_numbers() -> None:
    from src import treatment_facts

    text = "\n".join(treatment_facts.instruction_lines(FACTS))
    assert "17,335 students have an outcome (X4EVRATNDCLG)" in text
    assert "14,042 of them have a value of X1MTHEFF; 3,293 have none" in text
    assert "1,476 not taking a mathematics course in fall 2009 (code -7)" in text
    assert "THE RULE: right after you drop the rows with no outcome, drop every row whose X1MTHEFF is empty" in text
    assert "BEFORE the treatment is coded, before the train/test split and before any imputation" in text
    assert "never impute, scale or encode the treatment column" in text
    assert "DEFINITION, not a fitted parameter" in text
    # One tie rule for every run, whatever a run's refined spec words it as
    # (1 of 21 recorded specs said "strictly above").
    assert "the same in every run whatever words the specification above uses for it" in text
    assert "It is 0.1. Code 1 where the value is AT OR ABOVE the median (8,247 students) and 0 below it (5,795)" in text
    assert "together must hold 14,042 rows, 8,247 at 1 and 5,795 at 0" in text
    assert "rows_dropped_missing_covariates" in text
    assert "-1.00 is a value" in text


def test_a_derived_treatment_and_a_run_the_host_cannot_count() -> None:
    from src import treatment_facts

    derived = dict(
        FACTS,
        treatment_variable="apmth_credit_any_derived",
        source_column="X3TCREDAPMTH",
        n_with_outcome_and_treatment_value=16487,
        n_with_outcome_no_treatment_value=848,
        no_treatment_value_by_reason=[{"code": "-8", "n": 848, "label": None}],
        arms={"known": True, "rule": "0/1", "n_treated": 2863, "n_control": 13624},
    )
    text = "\n".join(treatment_facts.instruction_lines(derived))
    assert "848 no value (code -8)" in text
    assert "apmth_credit_any_derived (built from X3TCREDAPMTH) are empty in the file" in text
    assert "2,863 have the treatment (1) and 13,624 do not (0)" in text
    assert "median" not in text.lower().replace("compared with a median", "")
    # Nothing is said where there is nothing to say.
    assert treatment_facts.instruction_lines(None) == []
    assert treatment_facts.instruction_lines({"countable": False, "why_not": "x"}) == []


def _data_engineer(out: Path, facts: dict | None):
    from src.agents.data_engineer import DataEngineer

    out.mkdir(parents=True, exist_ok=True)
    manifest = {"columns": {}, "derived": {}}
    if facts is not None:
        manifest["treatment_facts"] = facts
        manifest["columns"] = {
            "X1MTHEFF": {"reserved_code_cells": {"-7": 2113, "-8": 2059, "-9": 572}},
            "X1SES": {"reserved_code_cells": {"-8": 2059}},
            "X1SEX": {"n_missing": 3},
        }
    (out / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(out))
    de._extraction = SimpleNamespace(
        path=str(out / "analytic_input.csv"),
        manifest_path=str(out / "data_manifest.json"),
        n_rows=23503,
        n_columns=12,
        columns=["X1MTHEFF", "X4EVRATNDCLG"],
    )
    de._extraction_failed = None
    de._derived_manifest = lambda: {}
    de._value_label_context = lambda: ""
    return de


def test_the_data_engineers_message_holds_the_rule_for_a_causal_run_only(tmp_path: Path) -> None:
    message = _data_engineer(tmp_path / "causal", FACTS)._build_user_message(
        {"task_type": "causal_itr"}, "registry: {}", None
    )
    assert "## The treatment: who is analysed (counted by the host from analytic_input.csv)" in message
    assert "together must hold 14,042 rows, 8,247 at 1 and 5,795 at 0" in message
    # What the host read as empty: the extraction's rule in words, then the
    # columns and codes of this run's file from its manifest. (The first cut
    # said "every reserved code is an empty cell already", which is false
    # for a numeric column the registry gives no range.)
    assert "every reserved code is an empty cell already" not in message
    assert (
        "in a continuous variable that has a range in the registry, every whole "
        "negative number below that range"
    ) in message
    assert "In this file, by column (codes): X1MTHEFF (-7, -8, -9); X1SES (-8)." in message
    assert (
        "In a continuous variable that has no range in the registry, a reserved code "
        "other than -8 and -9 is still a number in the file."
    ) in message
    # ELS:2002's BYSEX, categorical and stored as numbers, keeps -4 and -8.
    assert "where such a variable is stored as numbers, a reserved code may still be a number" in message
    assert "-8 and -9 in every numeric column" not in message
    assert "and no others" not in message  # labelled columns are emptied too and are not listed
    assert "Never turn numbers into missing values from ONE list of codes for the whole file" in message
    assert "such as -1.00 on a standardised scale, is a value" in message
    # A run with no count (a prediction run has none) is told nothing of the
    # treatment; and where the manifest lists no emptied code, it is told so.
    plain = _data_engineer(tmp_path / "prediction", None)._build_user_message(
        {"task_type": "prediction"}, "registry: {}", None
    )
    assert "## The treatment: who is analysed" not in plain
    assert "In this file no continuous variable held such a code." in plain
    assert "Never turn numbers into missing values from ONE list" in plain


def test_the_sentence_on_emptied_codes_claims_nothing_it_cannot_know(tmp_path: Path) -> None:
    """More columns than it lists, and a manifest that cannot be read."""
    de = _data_engineer(tmp_path / "many", FACTS)
    manifest = json.loads((tmp_path / "many" / "data_manifest.json").read_text(encoding="utf-8"))
    manifest["columns"] = {f"V{index:02d}": {"reserved_code_cells": {"-8": 1}} for index in range(43)}
    (tmp_path / "many" / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sentence = de._emptied_codes_sentence()
    assert "V39 (-8); and 3 more columns, listed in data_manifest.json under reserved_code_cells." in sentence
    assert "V40" not in sentence
    assert "any other numeric column" not in sentence
    (tmp_path / "many" / "data_manifest.json").write_text("not json", encoding="utf-8")
    unread = de._emptied_codes_sentence()
    assert "The manifest of this file could not be read" in unread
    assert "no continuous variable held such a code" not in unread


def test_the_prompt_and_the_skills_say_the_rule_and_no_longer_the_opposite() -> None:
    prompt = (ROOT / "agent_prompts" / "data_engineer.yaml").read_text(encoding="utf-8")
    assert "10. **In a causal run, a student with no treatment value is not analysed.**" in prompt
    assert "NEVER\n     impute, scale or encode the treatment" in prompt
    assert "see rule 10" in prompt

    contract = (
        ROOT / "skills" / "methodology" / "causal-data-engineer-contract" / "SKILL.md"
    ).read_text(encoding="utf-8")
    drop = contract.index("source_dataframe[source_dataframe[treatment_col].notna()]")
    split = contract.index("median = source_dataframe[treatment_col].median()")
    assert drop < split, "the rows with no treatment value go before the median is taken"
    assert "The treatment column goes to no imputer, scaler or encoder" in contract

    codes = (ROOT / "skills" / "dataset" / "hsls09-missing-codes" / "SKILL.md").read_text(encoding="utf-8")
    assert "missing_codes = [-1" not in codes
    assert "df.replace(missing_codes" not in codes
    assert "Treat ALL of these as `NaN`. The full list lives in the registry" not in codes
    assert "every WHOLE NEGATIVE number BELOW" in codes
    assert "`-7` on `X1MTHEFF`, whose range starts at `-2.92`" in codes
    assert "In a continuous variable that has no range in the registry" in codes
    assert "Never apply one list of codes to every column" in codes
    assert "`-1.00` is a score of the standardised scales" in codes

    # The two other skills that carried the withdrawn list. One is mandatory
    # for the Data Engineer; the other is shown to four more agents.
    quirks = (ROOT / "skills" / "dataset" / "hsls09-csv-format-quirks" / "SKILL.md").read_text(encoding="utf-8")
    assert "missing_codes = [-1" not in quirks and "df.replace(missing_codes" not in quirks
    assert "never one list for the whole" in quirks
    registry_skill = (
        ROOT / "skills" / "dataset" / "hsls09-variable-registry" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "treat all of these as missing" not in registry_skill
    assert "per variable, not one list for all" in registry_skill
    assert "It is not a list to apply to every column" in registry_skill
    assert "every whole negative number below a continuous variable's `range`" in registry_skill

    tiered = (
        ROOT / "skills" / "methodology" / "missingness-tiered-protocol" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert '"X1MTHEFF": {"pct_missing": 14.7, "imputation_method"' not in tiered
    assert "in a causal run neither is the treatment" in tiered

    conventions = (
        ROOT / "skills" / "dataset" / "hsls09-causal-conventions" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert 'an\nempty cell is not "below the median"' in conventions


def test_the_registries_and_the_skills_copy_are_not_changed_by_this_batch() -> None:
    """The union list of codes stays whole, and no line of a registry file is new.

    src/ideation/feasibility.py reads the list with each variable's range.
    The first cut shortened it; the second gave it a comment the agents are
    never shown (the registry is loaded and written out again, which drops
    comments) and added codes to three entries. A Phase 1i rule compares
    every registry entry a held-out spec references with its frozen state,
    so this cut changes no entry and no line: the extraction reads the
    ranges the registry has always had.
    """
    for path in (
        ROOT / "data_registry" / "datasets" / "hsls09_public.yaml",
        ROOT / "skills" / "dataset" / "hsls09-variable-registry" / "variable_registry.yaml",
    ):
        text = path.read_text(encoding="utf-8")
        registry = yaml.safe_load(text)
        general = [str(item) for item in registry["missingness"]["sentinel_codes_or_labels"]]
        numeric = [item for item in general if item.lstrip("-").isdigit()]
        assert numeric == ["-9", "-8", "-7", "-6", "-5", "-1"], (path.name, numeric)
        assert "general_code_labels" not in registry["missingness"], path.name
        assert "batch 30" not in text, path.name
    registry = yaml.safe_load(
        (ROOT / "data_registry" / "datasets" / "hsls09_public.yaml").read_text(encoding="utf-8")
    )

    def entries(node, found):
        if isinstance(node, dict):
            if isinstance(node.get("name"), str) and "type" in node:
                found[node["name"]] = node
            for value in node.values():
                entries(value, found)
        elif isinstance(node, list):
            for value in node:
                entries(value, found)
        return found

    found = entries(registry, {})
    for name in ("X1MTHEFF", "X1MTHINT", "X1MTHUTI"):
        assert "codebook" not in found[name], name
    # As the entry has had it. By the codebook it is 20.18 (the figure counts
    # 171 students at the score -1.00); the entry is left as it is.
    assert found["X1MTHEFF"]["pct_missing"] == 20.91


def test_the_retry_sentence_no_longer_says_to_impute_the_treatment() -> None:
    import inspect

    from src.orchestrator import Orchestrator

    source = inspect.getsource(Orchestrator._validate_de_outputs)
    assert "impute EVERY remaining column" in source
    assert "The one exception is the treatment of a causal" in source
    assert "it is never imputed" in source
