"""Cache-friendly prompt layout (Phase 1j WP-T T1).

DeepSeek's context cache bills a prompt prefix it has already seen at a 50th of
the price of the same tokens uncached (off-peak list: 0.003 vs 0.15 US$/M,
PHASE1J_PLAN.md section 8.2). A request pays full price from the first byte
that differs from an earlier request, and only whole 64-token cache blocks are
served. So a prompt's cheap part is the longest prefix it shares with an
earlier call of the same agent -- same run, and because the provider cache is
global and time-based, earlier runs too.

The layout rule the four prompt-building agents follow (plan section 8.2, T1):

1. everything the run's calls share goes first, in a fixed order;
2. everything that changes from call to call goes last: the draft so far, then
   the critique, then the section brief last of all;
3. per-call data (number subsets, counters, memory summaries) never reaches
   the shared head;
4. JSON in a prompt is deterministic (sort_keys) and compact
   (separators=(",", ":")) so equal content produces equal bytes and the
   prompt carries no formatting padding. data_report.json is the one
   documented exception: it keeps indent=2, the recorded artifact's own
   format.

T0 measured the recorded 1i layout (runs/phase1j_cache_layout.md): the Writer's
per-section verified-numbers block stood in FRONT of the run-shared context, so
the Writer's big section calls shared only the system prompt. T1 moves the
per-call blocks after the shared context; this module gives the four agents one
place for that composition and one serializer.

The helpers here only compose strings and serialize JSON. They never add,
drop or rewrite content, and they keep the blocks in the order their caller
passes. Two things inside a block do change, both deliberately: sort_keys
reorders the keys of every JSON object (canonical bytes, so equal content
caches equally) and the compact separators change the whitespace. T1 changes
the order of the blocks and the format of the same information, never what an
agent reads (owner's call, 2026-11-06).
"""
from __future__ import annotations

import json
from typing import Any, Iterable

#: Separators for the compact prompt JSON: no spaces, no indentation.
JSON_SEPARATORS = (",", ":")


def json_text(value: Any, *, indent: int | None = None) -> str:
    """Deterministic JSON text for a prompt block.

    sort_keys makes the bytes a function of the content alone: a dict built in
    a different insertion order (a resumed run, a different cycle) serializes
    identically, so the provider cache still matches. Compact by default;
    indent is kept only for data_report.json (see data_report_block).
    """
    if indent is None:
        return json.dumps(
            value, sort_keys=True, separators=JSON_SEPARATORS, ensure_ascii=True
        )
    return json.dumps(value, sort_keys=True, indent=indent, ensure_ascii=True)


def json_block(value: Any) -> str:
    """A fenced, compact JSON block for a prompt."""
    return "```json\n" + json_text(value) + "\n```"


def data_report_block(value: Any) -> str:
    """The data_report.json block: deterministic, but indented.

    The plan's exception (section 8.2): data_report.json keeps indent=2, the
    recorded artifact's own format. Sorting keys is still safe there.
    """
    return "```json\n" + json_text(value, indent=2) + "\n```"


def yaml_block(text: str) -> str:
    """A fenced YAML block (unchanged formatting; the dump is deterministic)."""
    return "```yaml\n" + text + "```"


def compose_blocks(*blocks: Iterable[str | None] | str | None) -> str:
    """Compose prompt blocks in the given order, separated by one blank line.

    Empty/None blocks are skipped, so a conditional block does not leave a
    gap. This is the single place that decides the join, which keeps the
    shared head byte-identical between calls that pass the same blocks.
    """
    flat: list[str] = []
    for block in blocks:
        if block is None:
            continue
        if isinstance(block, str):
            if block:
                flat.append(block)
            continue
        for item in block:
            if item:
                flat.append(item)
    return "\n\n".join(flat)
