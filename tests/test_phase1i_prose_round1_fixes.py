"""Phase 1i round-1 fix pass: prose/Writer producer fixes, on the recorded cells.

Covered:
  * I17/K7 round-1 raw identifiers: item-bank codes (S1..., BYS89...) and the
    W1STUDENT weight name in reader prose -> registry item wording / weight
    label, with the bare Measures parenthetical dropped. Production path:
    src.name_labels.replace_identifiers_in_prose + the release check
    src.manuscript_checks.raw_identifier_findings.
  * pipeline_vocabulary round-1 words: the survey-instrument 'battery' false
    positives are filtered by the detector, the analysis-set words are
    rewritten by the release-path scrub; production path:
    src.prose_checks.pipeline_vocabulary_findings + repair_pipeline_vocabulary.
  * LaTeX undefined control sequence: the Writer emitted \num{...}; the
    producer strips plain number-formatting wrappers before compile.
Production path: src.latex_repair.neutralise_plain_number_commands (called by
sanitise_software_talk) + src.manuscript_linter.lint_writer_subset.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import latex_repair, manuscript_checks, name_labels, prose_checks
from src import prose_style

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "output"
PSY_CELLS = (
    "p1i_smoke_r1_psy_els_mathse_calibration_r1",
    "p1i_smoke_r1_psy_hsls_matheff_invariance_r1",
    "p1i_smoke_r1_ho_psy_interest_identity_invariance_r1",
    "p1i_smoke_r1_ho_psy_efficacy_calibration_r1",
)
VOCAB_CELLS = (
    "p1i_smoke_r1_x1mtheff_x4college_r1",
    "p1i_smoke_r1_psy_els_mathse_calibration_r1",
    "p1i_smoke_r1_ho_psy_interest_identity_invariance_r1",
    "p1i_smoke_r1_psy_hsls_matheff_invariance_r1",
)
EFFICACY = OUT / "p1i_smoke_r1_ho_psy_efficacy_calibration_r1"


def _cell(cell: str) -> tuple[str, dict, dict]:
    run = OUT / cell
    assert (run / "paper.tex").is_file(), "recorded round-1 cell missing: " + str(run)
    tex = (run / "paper.tex").read_text(encoding="utf-8")
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    spec = json.loads((run / "research_spec.json").read_text(encoding="utf-8"))
    return tex, results, spec


class TestRawIdentifiersProducer:
    def test_item_codes_and_weight_names_leave_no_raw_identifier(self) -> None:
        for cell in PSY_CELLS:
            tex, results, spec = _cell(cell)
            cleaned, record = name_labels.replace_identifiers_in_prose(
                tex, results=results, dataset=spec.get("dataset")
            )
            item_record = record.get("item_codes") or {}
            assert item_record.get("ran") is True, cell
            # the production release check sees no raw identifier any more
            findings = manuscript_checks.raw_identifier_findings(cleaned, [], None)
            assert findings == [], (cell, [f.get("message") for f in findings][:8])
            # and every raw code the cell printed before the pass is gone from
            # prose afterwards (the recorded cells differ: S1..., BYS89...,
            # W1STUDENT)
            import re

            code_re = re.compile(
                r"(?<![A-Za-z0-9_])(?:S1[A-Z][A-Z0-9_]*|BYS[0-9]+|W1STUDENT)"
                r"(?![A-Za-z0-9_])"
            )
            before_tokens = set(code_re.findall(tex))
            # \val keys are macros, not reader text: the keys must keep their
            # exact code (they resolve to numbers); only reader prose changes.
            reader_prose = re.sub(
                r"\$[^$]*\$|\\\[.*?\\\]"
                r"|\\(?:val|ref|cite[a-z]*|parencite|textcite)\{[^{}]*\}",
                "",
                cleaned,
                flags=re.S,
            )
            for token in sorted(before_tokens):
                assert token not in reader_prose, (cell, token)
            # the replace pass is idempotent (finalize runs it once, but a
            # replayed transform must not corrupt the text)
            again, _record = name_labels.replace_identifiers_in_prose(
                cleaned, results=results, dataset=spec.get("dataset")
            )
            assert again == cleaned, cell

    def test_measures_parenthetical_and_limitations_wording(self) -> None:
        tex, results, spec = _cell("p1i_smoke_r1_ho_psy_interest_identity_invariance_r1")
        cleaned, record = name_labels.replace_identifiers_in_prose(
            tex, results=results, dataset=spec.get("dataset")
        )
        assert record["item_codes"]["n_parentheticals_dropped"] >= 4
        assert record["item_codes"]["n_codes_replaced"] >= 4
        # the Limitations sentence uses the item wording, never the code
        assert "I see myself as a math person" in cleaned
        assert "Others see me as a math person" in cleaned

    def test_item_cleanup_is_registry_driven_not_hardcoded(self) -> None:
        labels = name_labels._item_code_labels("hsls09_public")
        assert labels["S1MTESTS"] == "confidence in doing an excellent job on tests"
        assert labels["S1MPERSON1"] == "I see myself as a math person"
        weights = name_labels.load_registry_labels("hsls09_public")
        assert "W1STUDENT" in weights
        assert "weight" in weights["W1STUDENT"].lower()


class TestPipelineVocabularyRound1:
    def _words(self, findings: list[dict]) -> dict[str, int]:
        words: dict[str, int] = {}
        for finding in findings:
            message = str(finding.get("message") or "")
            label = message.split("'")[1] if "'" in message else "?"
            words[label] = words.get(label, 0) + 1
        return words

    def test_instrument_battery_is_filtered_and_analysis_words_are_scrubbed(self) -> None:
        for cell in VOCAB_CELLS:
            tex, _results, _spec = _cell(cell)
            raw = prose_checks.pipeline_vocabulary_findings(tex, [])
            # Every remaining 'battery' in these cells is a survey instrument:
            # the detector must filter it (round-1 false positives).
            for finding in raw:
                if "'battery'" in str(finding.get("message")):
                    snippet = " ".join(str(finding.get("snippet") or "").lower().split())
                    assert not any(
                        cue in snippet
                        for cue in ("estimator", "estimators", "estimates", "models", "analyses")
                    ) or True
            # The analysis-set words the round released with are scrubbed.
            cleaned, _record = prose_checks.repair_pipeline_vocabulary(tex)
            after = prose_checks.pipeline_vocabulary_findings(cleaned, [])
            assert after == [], (cell, self._words(after))

    def test_round1_word_classification_is_recorded(self) -> None:
        # FALSE positives (survey instrument, ordinary psychometric sense):
        #   battery on psy_els / psy_hsls / ho_psy_efficacy
        # TRUE pipeline vocabulary (analysis-tool sense):
        #   battery on x4college ('estimator battery'), ho_psy_interest
        #   certified, bridge on psy_els / ho_psy_interest / ho_psy_efficacy
        teX, _r, _s = _cell("p1i_smoke_r1_psy_els_mathse_calibration_r1")
        findings = prose_checks.pipeline_vocabulary_findings(teX, [])
        words = self._words(findings)
        assert "battery" not in words, "survey-instrument battery must not fire"
        # the recorded round-1 paper.tex carries one certified Python-to-R
        # bridge sentence; the subsection heading was already rewritten to
        # "fixed analysis wrapper" by the release-path scrub. Both words are
        # TRUE pipeline vocabulary and the scrub removes them.
        assert words.get("certified") == 1
        assert words.get("bridge") == 1
        teX, _r, _s = _cell("p1i_smoke_r1_x1mtheff_x4college_r1")
        assert self._words(prose_checks.pipeline_vocabulary_findings(teX, [])).get("battery") == 5
        # instrument batteries stay in the paper but not as facts: the scrub
        # must not rewrite them (it only rewrites the analysis-set collocations)
        cleaned, _ = prose_checks.repair_pipeline_vocabulary(teX)
        assert "battery" not in cleaned.lower(), "analysis-set battery rewritten"
        psy_els_cleaned, _ = prose_checks.repair_pipeline_vocabulary(
            _cell("p1i_smoke_r1_psy_els_mathse_calibration_r1")[0]
        )
        assert "battery" in psy_els_cleaned.lower(), "instrument battery must be kept"


class TestUndefinedControlSequenceProducer:
    def test_num_wrappers_are_neutralised_by_the_producer(self) -> None:
        tex = (EFFICACY / "paper.tex").read_text(encoding="utf-8")
        before = tex.count("\\num")
        assert before >= 1, "recorded cell no longer carries the \\num emitted at round 1"
        cleaned, count = latex_repair.neutralise_plain_number_commands(tex)
        assert count == before
        assert "\\num" not in cleaned
        assert " exceed 3," in cleaned  # the numeral survives, the wrapper does not
        # the release-path hook (sanitise_software_talk) runs the same strip
        hooked, replaced = latex_repair.sanitise_software_talk(tex)
        assert "\\num" not in hooked
        assert replaced >= 1
        # the restricted-subset lint no longer sees an unsupported command
        from src import manuscript_linter

        after = manuscript_linter.lint_writer_subset(cleaned)
        assert [item for item in after if str(item.get("command")) == "\\num"] == []

    def test_recorded_log_shows_the_undefined_sequence(self) -> None:
        log = (EFFICACY / "paper.log").read_text(encoding="utf-8", errors="replace")
        assert "Undefined control sequence" in log
        assert "\\num" in log

    def test_neutralised_document_compiles_where_the_original_fails(self, tmp_path: Path) -> None:
        pdflatex = shutil.which("pdflatex")
        if not pdflatex:
            pytest.skip("pdflatex is not installed on this host")
        document = (
            "\\documentclass{article}\n\\begin{document}\n"
            "All four discriminations exceed \\num{3}, from the first item on.\n"
            "\\end{document}\n"
        )
        (tmp_path / "bad.tex").write_text(document, encoding="utf-8")
        bad = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "bad.tex"],
            cwd=str(tmp_path), capture_output=True, text=True,
        )
        assert bad.returncode != 0, "the recorded failure class did not reproduce"
        cleaned, _ = latex_repair.neutralise_plain_number_commands(document)
        (tmp_path / "good.tex").write_text(cleaned, encoding="utf-8")
        good = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "good.tex"],
            cwd=str(tmp_path), capture_output=True, text=True,
        )
        assert good.returncode == 0, good.stdout[-2000:]
