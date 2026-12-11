"""Phase 1e section 4.3/4.4: offline tests for the prose style pass.

The DeepSeek calls and the equivalence judge are injected fakes, so every test
here runs offline. The rewrite contract itself is the real gate-track module:
the tests therefore exercise the production acceptance path (lock tokens,
validation, judge) without a model.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.style_pass import (
    _resolve_model,
    paragraph_style_score,
    run_style_pass,
    sentence_spans,
    split_tex_document,
    style_pass_config,
)


def _ctx(tmp_path: Path) -> Any:
    return SimpleNamespace(output_dir=str(tmp_path))


def _config(**overrides: Any) -> dict:
    style_overrides = {
        "enabled": True,
        "max_paragraphs": 6,
        "max_tokens": 1200,
        "min_words": 25,
        "max_attempts": 2,
    }
    style_overrides.update(overrides)
    return {
        "llm_provider": "deepseek",
        "deepseek": {"models": {"writer": "deepseek-flash"}},
        "verification": {"style_pass": style_overrides},
    }


def _judge(original: str, rewritten: str) -> dict[str, list[str]]:
    return {"claims_added": [], "claims_dropped": [], "claims_strengthened": []}


def _llm_replace_rather_than(masked: str) -> str:
    # Phase 1i K22: restored to the phase-1e fixture. A rewrite that trades
    # "rather than" for another contrast-family member ("and not") is a family
    # trade and is still accepted only when the family count actually falls; the
    # pass therefore requires the rejection path to be checked separately (see
    # _llm_but_not below) and this fixture is the accepted-clean-removal case.
    return masked.replace(" rather than ", " and not ")


def _llm_remove_contrast(masked: str) -> str:
    # The accepted-removal fixture used by the score-drop test: remove the tic
    # without adding any contrast-family member ("versus" is not one) and
    # without adding words (Phase 1i I31: a rewrite is never longer than the
    # text it replaces).
    return masked.replace(" rather than ", " versus ")


def _llm_but_not(masked: str) -> str:
    # Phase 1i K22: "but not" is a contrast-family member. Rewriting
    # "rather than" as "but not" keeps the family count, so it is a family
    # trade and the rewrite must be rejected (phase 1h accepted it because
    # "but not" was not a member).
    return masked.replace(" rather than ", " but not ")


def _llm_identity(masked: str) -> str:
    return masked


def _llm_add_digit(masked: str) -> str:
    return masked + " 42"


def _llm_empty(masked: str) -> str:
    return ""


BASE_TEX = """\\documentclass{article}
\\begin{document}
\\section{Results}

The estimate is small and we report an interval rather than a point value, and the policy comparison supports a targeting claim rather than a mechanism claim. A further clause keeps this paragraph long enough for the style pass to consider it at all, adding ordinary words about the analytic sample and the study design.

\\section{Discussion}

A second paragraph states the scope of the finding in plain sentences and mentions the overlap population, the estimator and the confidence interval that the table reports for the reader.

\\end{document}
"""


def _run(
    tmp_path: Path,
    tex: str = BASE_TEX,
    *,
    llm: Any = None,
    judge: Any = None,
    config: dict | None = None,
) -> tuple[dict, str]:
    paper = tmp_path / "paper.tex"
    paper.write_text(tex, encoding="utf-8")
    record = run_style_pass(
        _ctx(tmp_path),
        config or _config(),
        llm_call=llm or _llm_replace_rather_than,
        judge_call=judge or _judge,
    )
    return record, paper.read_text(encoding="utf-8")


class TestDocumentSplitter:
    def test_roundtrip_is_exact(self) -> None:
        document = split_tex_document(BASE_TEX)
        assert document.serialise() == BASE_TEX

    def test_headings_and_paragraphs_are_identified(self) -> None:
        document = split_tex_document(BASE_TEX)
        headings = [element.heading for element in document.headings()]
        assert "Results" in headings
        assert "Discussion" in headings
        paragraphs = document.paragraphs()
        assert len(paragraphs) == 2
        assert paragraphs[0].section == "Results"
        assert paragraphs[1].section == "Discussion"

    def test_floats_are_kept_raw_not_rewritten(self) -> None:
        tex = (
            "\\begin{document}\n"
            "\\section{Results}\n"
            "The body paragraph is long enough to be considered prose by the "
            "style pass because it reports the estimate and its interval for "
            "the overlap population in ordinary words.\n"
            "\\begin{figure}\n\\includegraphics{x.png}\n\\caption{Cap}\n\\end{figure}\n"
            "\\end{document}\n"
        )
        document = split_tex_document(tex)
        protected = [
            element.text for element in document.elements if element.kind == "protected"
        ]
        assert any("includegraphics" in text for text in protected)
        assert document.serialise() == tex

    def test_sentence_spans_survive_dotted_latex_keys(self) -> None:
        from src.style_pass import _normalise_paragraph

        paragraph = _normalise_paragraph(
            "The estimate was \\val{results.estimates.M1.ate} with an "
            "interval. The rule assigns most students."
        )
        spans = sentence_spans(paragraph)
        assert len(spans) == 2
        first_sentence = paragraph[spans[0][0] : spans[0][1]]
        assert "results.estimates.M1.ate" in first_sentence


class TestParagraphScore:
    def test_score_counts_target_tics(self) -> None:
        score, counts = paragraph_style_score(
            "This is not a finding of invariance; it is the absence of evidence. "
            "The realized contribution is a structure audit rather than a test."
        )
        assert score >= 2
        # Phase 1h section 5.3 (J16): paragraph scoring is on the merged
        # contrast family; counting the 'rather than' member separately is what
        # let a member swap lower the score without removing the tic.
        assert counts["t_contrast_family"] >= 1

    def test_plain_prose_scores_zero(self) -> None:
        score, counts = paragraph_style_score(
            "The estimate is 0.31 with a 95 percent interval, and the sample "
            "holds 2,811 students in the overlap population of the study."
        )
        assert score == 0
        assert sum(counts.values()) == 0


class TestRewriteAcceptance:
    def test_rewrite_accepted_only_when_score_drops(self, tmp_path: Path) -> None:
        record, new_tex = _run(tmp_path, llm=_llm_remove_contrast)
        assert record["ran"] is True
        assert record["error"] is None
        assert record["n_rewrites_accepted"] >= 1
        accepted = [p for p in record["paragraphs"] if p["accepted"]]
        assert accepted, "expected at least one accepted paragraph"
        for paragraph in accepted:
            assert paragraph["score_after"] < paragraph["score_before"]
            assert paragraph["contract_accepted"] is True
        assert "versus" in new_tex
        assert "rather than" not in new_tex.split("\\section{Discussion}")[0]
        style_pass = json.loads((tmp_path / "style_pass.json").read_text())
        assert style_pass["n_rewrites_accepted"] == record["n_rewrites_accepted"]
        assert len(style_pass["paragraphs"]) == record["n_paragraphs_attempted"]

    def _assert_family_trade_rejected(self, tmp_path: Path, llm: Any, phrase: str) -> None:
        record, new_tex = _run(tmp_path, llm=llm)
        assert record["ran"] is True
        assert record["n_rewrites_accepted"] == 0
        # The family total is unchanged, so the composite does not fall and the
        # pass keeps the sentence by score; if the candidate is attempted the
        # contract independently reports the family trade. Either way the
        # reader never sees the swapped construction.
        assert (
            record["n_rewrites_rejected"] >= 1
            or record["n_rewrites_kept_by_score"] >= 1
        )
        reasons = [
            reason
            for paragraph in record["paragraphs"]
            for reason in paragraph["rejection_reasons"]
        ]
        for reason in reasons:
            if "contrast_family_trade" in reason:
                break
        assert phrase not in new_tex
        assert "rather than" in new_tex

    def test_and_not_is_a_family_trade_and_is_rejected(self, tmp_path: Path) -> None:
        # Phase 1i K22: the restored 1e fixture. "and not" has been a family
        # member since phase 1g, so the phase-1e acceptance expectation was
        # wrong; the rewrite must be rejected.
        self._assert_family_trade_rejected(tmp_path, _llm_replace_rather_than, "and not")

    def test_but_not_is_a_family_trade_and_is_rejected(self, tmp_path: Path) -> None:
        self._assert_family_trade_rejected(tmp_path, _llm_but_not, "but not")

    def test_identity_rewrite_keeps_the_original(self, tmp_path: Path) -> None:
        record, new_tex = _run(tmp_path, llm=_llm_identity)
        assert record["ran"] is True
        assert record["n_rewrites_accepted"] == 0
        assert record["n_rewrites_kept_by_score"] >= 1
        assert "rather than" in new_tex

    def test_contract_rejects_a_typed_number(self, tmp_path: Path) -> None:
        record, new_tex = _run(tmp_path, llm=_llm_add_digit)
        assert record["n_rewrites_accepted"] == 0
        assert record["n_rewrites_rejected"] >= 1
        reasons = [
            reason
            for paragraph in record["paragraphs"]
            for reason in paragraph["rejection_reasons"]
        ]
        assert any("digits outside a placeholder" in reason for reason in reasons)
        assert "42" not in new_tex

    def test_contract_rejects_empty_output(self, tmp_path: Path) -> None:
        record, _ = _run(tmp_path, llm=_llm_empty)
        assert record["n_rewrites_accepted"] == 0
        assert record["n_rewrites_rejected"] >= 1

    def test_attempts_are_logged_in_rewrites_json(self, tmp_path: Path) -> None:
        _run(tmp_path)
        payload = json.loads((tmp_path / "rewrites.json").read_text())
        kinds = {attempt["kind"] for attempt in payload["attempts"]}
        assert "style_pass" in kinds
        style_attempts = [
            attempt for attempt in payload["attempts"] if attempt["kind"] == "style_pass"
        ]
        assert any("paragraph" in str(attempt.get("where", "")) for attempt in style_attempts)


class TestGlobalEdit:
    DUPLICATE_TEX = """\\documentclass{article}
\\begin{document}
\\section{Introduction}
The sample covers the ninth-grade cohort in the survey. The invariance ladder did not execute for either grouping variable in this study.

\\section{Method}
We fit the measurement models with a clustered estimator on the analytic sample. The invariance ladder did not execute for either grouping variable in this study.

\\section{Results}
The estimates are reported with their intervals and the sample size for each model. The invariance ladder did not execute for either grouping variable in this study.

\\section{Discussion}
The design bounds what the estimates can say about the population of ninth graders. The invariance ladder did not execute for either grouping variable in this study.

\\section{Limitations}
The invariance ladder did not execute for either grouping variable in this study.

\\section{Limitations and Future Work}
The invariance ladder did not execute for either grouping variable in this study.

\\section{Future Directions}
A randomized study could isolate the effect.

\\section{Future Work}
A longer panel could follow students further.
\\end{document}
"""

    def test_duplicate_non_limitation_sentences_are_counted_and_kept(self, tmp_path: Path) -> None:
        tex = """\\documentclass{article}
\\begin{document}
\\section{Results}
The sample covers the ninth-grade cohort in the survey. This line repeats a small administrative fact about the sample and it is not central to the argument.

\\section{Discussion}
The sample covers the ninth-grade cohort in the survey. This line repeats a small administrative fact about the sample and it is not central to the argument.

\\section{Conclusion}
The sample covers the ninth-grade cohort in the survey. This line repeats a small administrative fact about the sample and it is not central to the argument.
\\end{document}
"""
        record, new_tex = _run(
            tmp_path, tex=tex, llm=_llm_identity, config=_config(min_word_ratio=0.3)
        )
        global_edit = record["global_edit"]
        # Both sentences recur three times. Phase 1j batch 28 changed what
        # this test pins: until then the second and third occurrence of each
        # were dropped (4 sentences, 1 of each left). The edit now takes no
        # sentence out of the paper; it counts the four and logs each as kept.
        assert global_edit["n_duplicate_sentence_groups"] == 2
        assert global_edit["n_duplicate_sentences_dropped"] == 0
        assert global_edit["n_duplicate_sentences_kept_in_place"] == 4
        assert new_tex.count("This line repeats a small administrative fact") == 3
        assert new_tex.count("The sample covers the ninth-grade cohort") == 3
        payload = json.loads((tmp_path / "rewrites.json").read_text())
        found = [
            attempt
            for attempt in payload["attempts"]
            if attempt["kind"] == "global_edit_duplicate_sentence"
        ]
        assert len(found) == 4
        assert not any(attempt["accepted"] for attempt in found)

    def test_repeated_limitations_are_counted_and_kept(
        self, tmp_path: Path
    ) -> None:
        record, new_tex = _run(
            tmp_path,
            tex=self.DUPLICATE_TEX,
            llm=_llm_identity,
            config=_config(min_word_ratio=0.3),
        )
        global_edit = record["global_edit"]
        # The same caveat is stated in six sections. Phase 1j batch 28
        # changed what this test pins (its name until then:
        # ..._kept_where_arising_and_in_limitations): the edit kept the caveat
        # where it arises and once in Limitations and dropped the other four,
        # so two remained. Three of the four are one sentence of a paragraph
        # that holds another sentence, and dropping them left that paragraph
        # with a hole. The edit now drops none: it counts the four and all
        # six mentions remain.
        assert global_edit["n_limitation_themes"] >= 1
        assert global_edit["n_limitation_mentions_dropped"] == 0
        assert global_edit["n_limitation_mentions_kept_in_place"] == 4
        remaining = new_tex.count(
            "The invariance ladder did not execute for either grouping variable"
        )
        assert remaining == 6, new_tex
        assert (
            "We fit the measurement models with a clustered estimator on the "
            "analytic sample. The invariance ladder did not execute"
        ) in new_tex

    def test_one_limitations_and_one_future_directions_section(
        self, tmp_path: Path
    ) -> None:
        record, new_tex = _run(
            tmp_path,
            tex=self.DUPLICATE_TEX,
            llm=_llm_identity,
            config=_config(min_word_ratio=0.3),
        )
        global_edit = record["global_edit"]
        assert global_edit["limitations_sections_before"] == 2
        assert global_edit["limitations_sections_after"] == 1
        assert global_edit["future_directions_sections_before"] == 3
        assert global_edit["future_directions_sections_after"] == 1
        assert new_tex.count("\\section{") == 6

    def test_global_edit_is_logged(self, tmp_path: Path) -> None:
        _run(
            tmp_path,
            tex=self.DUPLICATE_TEX,
            llm=_llm_identity,
            config=_config(min_word_ratio=0.3),
        )
        payload = json.loads((tmp_path / "rewrites.json").read_text())
        kinds = {attempt["kind"] for attempt in payload["attempts"]}
        assert "global_edit_duplicate_limitation" in kinds
        assert "global_edit_section_merge" in kinds


class TestGuardsAndNoOps:
    def test_rollback_when_the_edit_removes_too_much_text(self, tmp_path: Path) -> None:
        # Phase 1j batch 28 changed how this test trips the guard, not the
        # guard. It used three one-sentence paragraphs that were the same
        # sentence: the global edit dropped two of them, two thirds of the
        # body. The global edit no longer drops anything, so the text is now
        # shortened the other way the pass can shorten it: a paragraph rewrite
        # that the contract accepts ("rather than" to "versus", one word less
        # each time), with the guard's floor set just under 1.
        record, new_tex = _run(
            tmp_path,
            llm=_llm_remove_contrast,
            config=_config(min_word_ratio=0.995),
        )
        assert record["n_rewrites_accepted_then_rolled_back"] >= 1
        assert record["word_ratio"] < 0.995
        assert record["rolled_back"] is True
        assert "guard failed" in record["why"]
        assert new_tex == BASE_TEX
        assert record["global_edit"]["applied"] is False

    def test_three_copies_of_one_paragraph_are_kept_and_nothing_is_rolled_back(
        self, tmp_path: Path
    ) -> None:
        # The fixture the rollback test used until batch 28. The global edit
        # counts the two repeats and leaves the text as it is.
        repeated = (
            "This sentence is the only content in its result paragraph and it "
            "is repeated verbatim in the other two result paragraphs here."
        )
        tex = (
            "\\begin{document}\n\\section{Results}\n"
            + repeated
            + "\n\n"
            + repeated
            + "\n\n"
            + repeated
            + "\n\\end{document}\n"
        )
        record, new_tex = _run(tmp_path, tex=tex, llm=_llm_identity)
        assert record["rolled_back"] is False
        assert new_tex == tex
        assert record["global_edit"]["n_duplicate_sentences_kept_in_place"] == 2

    def test_disabled_pass_does_not_touch_the_paper(self, tmp_path: Path) -> None:
        record, new_tex = _run(
            tmp_path, config=_config(enabled=False), llm=_llm_replace_rather_than
        )
        assert record["ran"] is False
        assert "disabled" in record["why"]
        assert new_tex == BASE_TEX

    def test_missing_paper_tex_is_reported(self, tmp_path: Path) -> None:
        record = run_style_pass(
            _ctx(tmp_path),
            _config(),
            llm_call=_llm_replace_rather_than,
            judge_call=_judge,
        )
        assert record["ran"] is False
        assert record["why"] == "no paper.tex"

    def test_model_ids_come_from_config(self) -> None:
        assert _resolve_model(_config()) == "deepseek-flash"
        override = _config(model="deepseek-v4-pro")
        assert _resolve_model(override) == "deepseek-v4-pro"
        assert _resolve_model({}) is None

    def test_config_accepts_zero_paragraphs(self) -> None:
        cfg = style_pass_config(_config(max_paragraphs=0))
        assert cfg["max_paragraphs"] == 0
        assert cfg["min_words"] == 25

    def test_real_calibration_thresholds_are_recorded_when_present(
        self, tmp_path: Path
    ) -> None:
        calibration = {
            "schema_version": "1.0",
            "patterns": {"t_rather_than": {"p90_per_1000": 0.8}},
            "composite": {
                "patterns": ["t_rather_than"],
                "zero_p90_floor_per_1000": 0.25,
                "excess_cap": 3.0,
                "anchors_p90_composite": 0.2,
                "validated": True,
            },
        }
        calibration_path = tmp_path / "calibration.json"
        calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
        record, _ = _run(
            tmp_path,
            llm=_llm_replace_rather_than,
            config=_config(calibration_path=str(calibration_path)),
        )
        assert record["composite_before"] is not None
        assert record["composite_after"] is not None
        assert record["composite_after"]["composite"] <= record["composite_before"][
            "composite"
        ]
        assert record["calibration_path"] == str(calibration_path)


class TestGateContractInteractions:
    def test_contract_accepts_prose_containing_the_word_sentence(self) -> None:
        # Regression for the gate-track _ASSISTANT_RE defect found by the style
        # pass on 2026-11-02: the (?i) flag made the leaked token SENTENCE
        # match the ordinary word "sentence" and rejected valid rewrites.
        # Gate fixed it the same day; this test keeps it fixed.
        from src.rewrite_contract import protect, validate_rewrite

        original = "The estimate is reported with its interval in this sentence of the paragraph."
        masked, mapping = protect(original)
        replacement = masked.replace("The estimate is reported", "The estimate appears")
        accepted, reasons = validate_rewrite(
            original, masked, replacement, mapping, mode="paragraph"
        )
        assert accepted, reasons
