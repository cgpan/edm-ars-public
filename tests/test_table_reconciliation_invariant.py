"""Table-numeral reconciliation reaches VERIFYING (audit issue 2).

The linter could already tell whether a table's cells came from the artifacts,
but only the review gate called it, and the gate ships off. In a default run the
strongest fabrication signature available to this system -- a table of numbers
that exist nowhere on disk -- was never checked.

These tests drive the invariant directly: a table of invented cells, a table
whose cells are all real, and an honest "could not check".
"""
from __future__ import annotations

import json
from pathlib import Path

from src.invariants import RunArtifacts, check_table_numerals_unreconciled

PAPER_HEAD = r"""\documentclass{acmart}
\begin{document}
"""

PAPER_TAIL = r"""\end{document}
"""


def _paper(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "paper.tex"
    path.write_text(PAPER_HEAD + body + PAPER_TAIL, encoding="utf-8")
    return path


def _results(tmp_path: Path) -> None:
    payload = {
        "all_models": {
            "XGBoost": {"auc": 0.8123, "auc_ci_lower": 0.7901, "auc_ci_upper": 0.8344},
            "RandomForest": {"auc": 0.7902},
        }
    }
    (tmp_path / "results.json").write_text(json.dumps(payload), encoding="utf-8")


TABLE = r"""\begin{table}
\caption{Model comparison}
\label{tab:mc}
\begin{tabular}{lcc}
\toprule
Model & AUC & CI \\
\midrule
XGBoost & %s & [%s, %s] \\
RandomForest & 0.790 & -- \\
\bottomrule
\end{tabular}
\end{table}
"""


class TestFlagged:
    def test_an_invented_table_fires(self, tmp_path: Path) -> None:
        _results(tmp_path)
        _paper(tmp_path, TABLE % ("0.931", "0.901", "0.955"))
        findings = check_table_numerals_unreconciled(RunArtifacts(str(tmp_path)))
        codes = [f.code for f in findings]
        assert "INV_TABLE_NUMERALS_UNRECONCILED" in codes

    def test_a_whole_invented_table_is_critical(self, tmp_path: Path) -> None:
        _results(tmp_path)
        _paper(tmp_path, TABLE % ("0.931", "0.901", "0.955"))
        (finding,) = [
            f
            for f in check_table_numerals_unreconciled(RunArtifacts(str(tmp_path)))
            if f.code == "INV_TABLE_NUMERALS_UNRECONCILED"
        ]
        assert finding.severity == "critical"
        assert finding.evidence["unmatched"] >= 3


class TestClean:
    def test_a_table_of_real_values_is_clean(self, tmp_path: Path) -> None:
        _results(tmp_path)
        _paper(tmp_path, TABLE % ("0.812", "0.790", "0.834"))
        assert check_table_numerals_unreconciled(RunArtifacts(str(tmp_path))) == []

    def test_a_paper_with_no_table_is_clean(self, tmp_path: Path) -> None:
        _results(tmp_path)
        _paper(tmp_path, "Just prose with 0.812 in it.")
        assert check_table_numerals_unreconciled(RunArtifacts(str(tmp_path))) == []

    def test_no_paper_is_clean(self, tmp_path: Path) -> None:
        assert check_table_numerals_unreconciled(RunArtifacts(str(tmp_path))) == []


class TestFailsClosed:
    def test_no_artifacts_says_so_rather_than_nothing(self, tmp_path: Path) -> None:
        _paper(tmp_path, TABLE % ("0.931", "0.901", "0.955"))
        findings = check_table_numerals_unreconciled(RunArtifacts(str(tmp_path)))
        assert [f.code for f in findings] == ["INV_NUMERAL_BINDING_SKIPPED"]

    def test_the_check_is_registered(self) -> None:
        from src.invariants import CHECKS

        assert check_table_numerals_unreconciled in CHECKS
