"""Regression: a valid \\shorttitle must not crash the writer reassembly.

The Phase 1e Writer emits its own short title; the validity check calls the
assembler's running_head helper. The alias was called by its unaliased name, so
every 1e cell with a valid \\shorttitle aborted at WRITING with
"name 'running_head' is not defined". A valid short title is the normal case,
so this test exercises that branch.
"""
from __future__ import annotations

import types

from src.agents.writer import Writer


def test_shorttitle_validity_path_does_not_raise() -> None:
    writer = object.__new__(Writer)
    writer.ctx = types.SimpleNamespace(dataset_name="hsls09_public", log=[])
    writer.agent_name = "Writer"
    writer.config = {}
    llm_latex = (
        "\\documentclass[man]{apa7}\n"
        "\\title{A Descriptive Title of the Study}\n"
        "\\shorttitle{A Descriptive Title}\n"
        "\\begin{document}\n\\maketitle\nBody text.\n\\end{document}\n"
    )
    template = (
        "\\documentclass[man]{apa7}\n"
        "\\title{%%PLACEHOLDER:TITLE%%}\n"
        "\\shorttitle{%%PLACEHOLDER:SHORTTITLE%%}\n"
        "\\authorsnames{%%PLACEHOLDER:AUTHORS%%}\n"
        "\\begin{document}\n"
        "\\maketitle\n%%PLACEHOLDER:PAPER_BODY%%\n\\end{document}\n"
    )
    tex = writer._reassemble_from_template(llm_latex, template)
    assert "\\shorttitle{A Descriptive Title}" in tex
    assert "..." not in tex.split("\\shorttitle{", 1)[1].split("}", 1)[0]