"""Phase 1j batch 38: host faults that the readers of round 107 found.

The software-name scrub (``src.latex_repair.sanitise_software_talk``):
- a bare "DoWhy" used as a modifier became "the sensitivity analysis", so round
  107's released paper read "two the sensitivity analysis refutation tests";
- its grammar step turned "the X package/module/library" into "the X" for any
  words X ("the mathematics-course module of the base-year questionnaire" lost
  its noun);
- it did not count its own substitutions, so finalize's content-repair step,
  which writes only when a count is above zero, dropped its edits on 8 recorded
  runs.
Every sentence below is from a recorded run's step-09 text.
"""
from __future__ import annotations

from src.latex_repair import sanitise_software_talk

RECORDED_MODIFIERS = {
    # r107 x1mtheff_x4college (released; reader A's flaw 9)
    "Rosenbaum bounds for the matched design, and two DoWhy refutation tests.":
        "Rosenbaum bounds for the matched design, and two refutation tests.",
    # r2 ho_cau_apmath_college
    "The planned DoWhy refutation checks did not execute.":
        "The planned refutation checks did not execute.",
    # r2 x1mtheff_itr
    "The DoWhy refutation battery ran two refuters.":
        "The refutation battery ran two refuters.",
    # r2 x1mtheff_x4college
    "The two DoWhy refutation checks were both completed.":
        "The two refutation checks were both completed.",
    # r93 x1mtheff_itr
    "We also planned two DoWhy refutation checks, a random common cause and a placebo treatment.":
        "We also planned two refutation checks, a random common cause and a placebo treatment.",
    # r96 / r100 / r103 (the second with its subsection heading before it)
    "The DoWhy placebo-treatment refuter returned a new effect.":
        "The placebo-treatment refuter returned a new effect.",
    "\\subsection{Sensitivity: Refuters and Positivity} The DoWhy placebo-treatment refuter returned a new effect.":
        "\\subsection{Sensitivity: Refuters and Positivity} The placebo-treatment refuter returned a new effect.",
}


def test_a_package_name_used_as_a_modifier_is_dropped_not_replaced() -> None:
    for before, after in RECORDED_MODIFIERS.items():
        fixed, count = sanitise_software_talk(before)
        assert fixed == after, (before, fixed)
        assert "the sensitivity analysis" not in fixed
        assert count >= 1


def test_a_dropped_name_that_began_a_sentence_leaves_a_capital() -> None:
    for before, after in (
        ("The checks follow. DoWhy refutation tests were run.", "The checks follow. Refutation tests were run."),
        ("\\subsection{Refuters} DoWhy placebo tests were run.", "\\subsection{Refuters} Placebo tests were run."),
        ("Line one ends here.\n\nDoWhy refutation tests were run.", "Line one ends here.\n\nRefutation tests were run."),
    ):
        assert sanitise_software_talk(before)[0] == after


def test_the_bare_name_and_its_phrases_keep_their_old_replacements() -> None:
    assert sanitise_software_talk("the DoWhy refuters ran")[0] == "The sensitivity refutation analyses ran"
    assert sanitise_software_talk("We used DoWhy for this.")[0] == "We used the sensitivity analysis for this."
    software = (
        "All analyses were run in Python 3.11.9 with pandas 2.2.3, numpy 1.26.4, "
        "scikit-learn 1.5.2, dowhy 0.13, econml 0.16.0, and networkx 3.4.2."
    )
    assert sanitise_software_talk(software) == (software, 0)


RECORDED_NOUNS = (
    # r1 psy_hsls_matheff_invariance: the noun of a questionnaire module
    "The seven items sit in the mathematics-course module of the base-year student questionnaire.",
    # r1 / r94 / r105 psychometric runs: R packages named in the methods
    "All estimation was carried out in R through the lavaan package for the confirmatory factor models.",
    "and the mirt package for the graded response model.",
    # r2 psy_els_mathse_calibration
    "Finally, the graded response model was estimated with the marginal maximum likelihood machinery of the item "
    "response package, and item-level fit statistics were not computed.",
    # r93 x1mtheff_itr (the Writer's own phrase; it reached the paper as "the sensitivity")
    "The refutation checks were not run in ITR mode, so the sensitivity package reports none.",
)


def test_the_grammar_step_leaves_a_noun_it_did_not_create() -> None:
    for sentence in RECORDED_NOUNS:
        assert sanitise_software_talk(sentence) == (sentence, 0), sentence


def test_the_grammar_step_still_repairs_its_own_phrases() -> None:
    assert sanitise_software_talk("the DoWhy library was unavailable")[0] == "The sensitivity analysis was unavailable"
    fixed = sanitise_software_talk("We ran the DoWhy module package checks.")[0]
    assert "the sensitivity analysis package" not in fixed


def test_the_count_includes_the_table_substitutions() -> None:
    # round 107's self-efficacy run: content_repairs.software_names_replaced read 0
    # although the scrub had swapped the name; finalize writes the step only when a
    # count is above zero.
    fixed, count = sanitise_software_talk("Two DoWhy refuters were run on the estimate.")
    assert fixed == "Two sensitivity refutation analyses were run on the estimate."
    assert count == 1


def test_a_package_name_that_is_the_subject_keeps_a_subject() -> None:
    # the batch's review: "DoWhy tested the estimate" must not lose its subject
    assert sanitise_software_talk("DoWhy tested the estimate.")[0] == "The sensitivity analysis tested the estimate."


def test_the_grammar_step_leaves_emphasis_and_articles_it_did_not_create() -> None:
    for sentence in (
        "The \\emph{a priori} plan names the A and B forms of the scale.",
        "We compare the A and the B arms.",
    ):
        assert sanitise_software_talk(sentence) == (sentence, 0), sentence


def test_the_count_includes_a_capital_the_scrub_restores() -> None:
    # round 106's prediction run: "zero. the XGBoost" (the batch's review)
    fixed, count = sanitise_software_talk("An increment indistinguishable from zero. the XGBoost model was best.")
    assert fixed == "An increment indistinguishable from zero. The XGBoost model was best."
    assert count == 1


def test_a_period_after_an_abbreviation_or_a_number_is_not_a_sentence_start() -> None:
    # the batch's second look: counted, the capital step would write these
    for sentence in (
        "The arms differ (treatment vs. the control group) in size.",
        "Some studies, e.g. the two cited here, use the same items.",
        "As reported by Smith et al. the effect was small.",
    ):
        assert sanitise_software_talk(sentence) == (sentence, 0), sentence


def test_a_period_after_a_number_ends_a_sentence() -> None:
    # the third look: "Fig. 2. the" is a real sentence end, and the scrub's own
    # replacement after "Table 2." must start with a capital
    assert sanitise_software_talk("The interval is shown in Fig. 2. the shaded band marks the bound.") == (
        "The interval is shown in Fig. 2. The shaded band marks the bound.", 1
    )
    assert sanitise_software_talk("The results are in Table 2. DoWhy was then used for the refuters.")[0] == (
        "The results are in Table 2. The sensitivity analysis was then used for the refuters."
    )


def test_a_package_name_before_a_verb_at_a_sentence_start_keeps_a_subject() -> None:
    # "tests" and "checks" can be verbs: without a determiner the name stays a subject
    assert sanitise_software_talk("DoWhy tests whether the estimate is robust.")[0] == (
        "The sensitivity analysis tests whether the estimate is robust."
    )
    # after a determiner they are nouns
    assert sanitise_software_talk("We ran the DoWhy checks on the estimate.")[0] == "We ran the checks on the estimate."


# ---------------------------------------------------------------------------
# The style pass's negation guard (the owner's word of 2026-11-20 lets the
# detector freeze record's style_prompt line follow src/style_pass.py for it)
# ---------------------------------------------------------------------------

from src.style_pass import negation_kept  # noqa: E402

RECORDED_REVERSALS = (
    # round 108, psychometric paper, p. 21
    ("The three estimates therefore span a band from the high eighties to the mid nineties, and the ordering is what "
     "the estimators imply rather than a sign of disagreement.",
     "The three estimates span a band from the high eighties to the mid nineties, and the ordering follows what the "
     "estimators imply, a sign of disagreement."),
    ("The graded-response model's marginal reliability is lower than either coefficient because it is computed on the "
     "latent metric with the category information rather than on the summed score.",
     "The graded-response model's marginal reliability is lower than either coefficient because it is computed on the "
     "latent metric with the category information, on the summed score."),
    # round 107, prediction paper, pp. 8 and 24
    ("That multidimensionality is a reason to test the constructs as a block rather than one scale at a time, and it is "
     "also a reason a block-level null would be informative.",
     "That multidimensionality argues for testing the constructs as a block, one scale at a time, and a block-level null "
     "would itself be informative."),
    ("Our estimate adds a bound on how much the four-scale block could add if it were entered as a block rather than one "
     "coefficient at a time.",
     "Our estimate adds a bound on how much the four-scale block could add if it were entered as a block, with one "
     "coefficient at a time."),
)


def test_the_negation_guard_refuses_every_recorded_reversal() -> None:
    for before, after in RECORDED_REVERSALS:
        ok, reason = negation_kept(before, after)
        assert not ok, after
        assert reason.startswith("negation_dropped:"), reason


def test_the_negation_guard_lets_a_tic_go_when_nothing_is_reversed() -> None:
    cases = (
        # the negated words leave with the negation
        ("The ordering is what the estimators imply rather than a sign of disagreement.",
         "The ordering is what the estimators imply."),
        # another negation takes its place
        ("We test the constructs as a block rather than one scale at a time.",
         "We test the constructs as a block instead of one scale at a time."),
        # "not only ... but also" adds; dropping it reverses nothing
        ("The scale is not only reliable but also valid in this sample.",
         "The scale is reliable and valid in this sample."),
        # unchanged negations
        ("The estimate is not significant, and the interval is wide.",
         "The estimate is not significant; the interval is wide."),
        # no negation at all
        ("The model converged on the full analytic sample.",
         "The model converged on the analytic sample."),
    )
    for before, after in cases:
        assert negation_kept(before, after) == (True, ""), after


# the batch's review: two more recorded reversals, three faithful rewrites the
# first cut refused (it anchored on the first occurrence of the word before the
# negation), and the weak triggers ("but", "non-") that reverse nothing alone
RECORDED_REVERSALS_FOUND_LATER = (
    # round 104, AP/IB ITR paper
    ("Machine learning models outperform ordinary least squares at recovering the true average effect, while not "
     "differing significantly from one another, and the neighborhoods most likely to benefit are identifiable.",
     "Machine learning models outperform ordinary least squares at recovering the true average effect, while differing "
     "significantly from one another, and the neighborhoods most likely to benefit are identifiable."),
    # round 93, self-efficacy ITR paper
    ("This guard was run on the training partition, which holds students; the restricted population of students is "
     "therefore a subset of the training partition and not of the full analytic sample.",
     "This guard was run on the training partition, which holds students; the restricted population of students is "
     "therefore a subset of the training partition and of the full analytic sample."),
)

RECORDED_FAITHFUL_REWRITES = (
    # round 92: the "not equal" stays
    ("Omega exceeds alpha here because it weights the items by their congeneric loadings rather than assuming equal "
     "true-score weights, and the loadings are not equal: the textbook item loads lowest and the assignment item highest.",
     "Omega exceeds alpha here because it weights the items by their congeneric loadings; alpha assumes equal "
     "true-score weights, and the loadings are not equal: the textbook item loads lowest and the assignment item highest."),
    # round 95: "not about whom to select" stays
    ("The second quantity is the treat-all-versus-treat-none contrast, not a targeting gain: it says that assigning the "
     "credit-taking action to every student is worth more than assigning it to none, which is a statement about the "
     "average contrast, not about whom to select.",
     "The second quantity is the treat-all-versus-treat-none contrast, a statement about the average contrast and not "
     "about whom to select: assigning the credit-taking action to every student is worth more than assigning it to none."),
    # round 106: "with and without disabilities" stays
    ("Educational expectations belong in the baseline rather than in the block under test, and they predicted college "
     "application for students with disabilities and for students without disabilities.",
     "Educational expectations belong in the baseline, and they predicted college application for students with "
     "disabilities and for students without disabilities."),
    # weak words count on both sides but trigger nothing
    ("That value is small but not negligible, which is why the clustered interval is reported.",
     "That value is small yet non-negligible, which is why the clustered interval is reported."),
)


def test_the_negation_guard_refuses_the_reversals_found_later() -> None:
    for before, after in RECORDED_REVERSALS_FOUND_LATER:
        assert not negation_kept(before, after)[0], after


def test_the_negation_guard_lets_a_kept_negation_pass() -> None:
    for before, after in RECORDED_FAITHFUL_REWRITES:
        assert negation_kept(before, after) == (True, ""), after


def test_the_style_pass_keeps_a_paragraph_whose_rewrite_reverses_it(tmp_path) -> None:
    # end to end: the rewrite reaches the paragraph pass, passes the judge, and
    # the guard keeps the original paragraph
    from types import SimpleNamespace

    from src.style_pass import run_style_pass

    tex = (
        "\\documentclass{article}\n\\begin{document}\n\\section{Results}\n\n"
        "The three estimates span a band from the high eighties to the mid nineties, and the ordering is what "
        "the estimators imply rather than a sign of disagreement. A further clause keeps this paragraph long enough "
        "for the style pass to consider it at all, adding ordinary words about the analytic sample and the design.\n\n"
        "\\end{document}\n"
    )
    paper = tmp_path / "paper.tex"
    paper.write_text(tex, encoding="utf-8")
    config = {
        "llm_provider": "deepseek",
        "deepseek": {"models": {"writer": "deepseek-flash"}},
        "verification": {"style_pass": {"enabled": True, "max_paragraphs": 6, "max_tokens": 1200,
                                        "min_words": 25, "max_attempts": 2}},
    }
    record = run_style_pass(
        SimpleNamespace(output_dir=str(tmp_path)),
        config,
        llm_call=lambda masked: masked.replace(" rather than ", ", "),
        judge_call=lambda original, rewritten: {"claims_added": [], "claims_dropped": [], "claims_strengthened": []},
    )
    assert "rather than a sign of disagreement" in paper.read_text(encoding="utf-8")
    assert record["n_rewrites_rejected_by_negation"] >= 1


def test_the_negation_guard_refuses_an_antonym_swap() -> None:
    # the second look: these triggers were dropped in the second cut and are back
    for before, after in (
        ("The comparison group lacks a pre-registered outcome, which limits the claim.",
         "The comparison group has a pre-registered outcome, which limits the claim."),
        ("The ninth-grade scale remains untested for invariance across school sectors in this sample.",
         "The ninth-grade scale remains tested for invariance across school sectors in this sample."),
        ("Students outside the common-support region were dropped before estimation.",
         "Students inside the common-support region were dropped before estimation."),
    ):
        assert not negation_kept(before, after)[0], after


def test_the_negation_guard_lets_non_go_a_known_pass() -> None:
    # "non-..." does not trigger (it refused three faithful recorded rewrites);
    # "non-significant" made "significant" therefore passes: a known pass
    assert negation_kept(
        "The difference between the two arms was non-significant at the conventional level.",
        "The difference between the two arms was significant at the conventional level.",
    ) == (True, "")


# ---------------------------------------------------------------------------
# The E-value method citation sits right after "E-value" (round 108's paper
# cited the methods paper as "the nearest prior finding")
# ---------------------------------------------------------------------------

from src.bibliography import ensure_evalue_method_citation  # noqa: E402

E_VALUE_TEX = (
    "\\subsection{The Bounded Conclusion}\n\n"
    "The estimated ATT is small and positive. It is fragile to unmeasured confounding by the E-value and Rosenbaum "
    "criteria, and it runs opposite to the nearest prior finding. The honest reading is narrow.\n"
)
E_VALUE_BIB = """@article{k_other,
  author    = {Lovelace, Ada},
  title     = {Another study},
  year      = {2024},
  journal   = {Journal of Testing},
  doi       = {10.1/other},
}
"""


def test_the_e_value_citation_follows_the_words_e_value() -> None:
    tex, _bib, record = ensure_evalue_method_citation(E_VALUE_TEX, E_VALUE_BIB)
    assert record["inserted"] == 1
    assert "by the E-value \\parencite{seed_vanderweele_ding2017} and Rosenbaum criteria" in tex
    assert "prior finding \\parencite" not in tex
    assert "nearest prior finding." in tex


def test_an_e_value_only_in_a_heading_gets_no_citation() -> None:
    # the batch's review: the old place put a lone citation right after the
    # heading (rounds 103 and 105 printed it)
    tex = "\\subsection{The E-value}\nThe estimate is fragile.\n"
    out, _bib, record = ensure_evalue_method_citation(tex, E_VALUE_BIB)
    assert "\\parencite{seed_vanderweele_ding2017}" not in out
    assert record["inserted"] == 0 and record["skipped_no_prose_mention"] == 1


def test_an_e_value_in_the_abstract_is_cited_at_the_words() -> None:
    # round 107's released abstract ended its sentence on "... rather than an
    # effect of raising self-efficacy (VanderWeele & Ding, 2017)"
    tex = (
        "\\abstract{The estimate is fragile to unmeasured confounding (E-value \\val{results.sensitivity.e_value_point} "
        "for the point estimate), so it describes a contrast between two observed student strata rather than an "
        "effect of raising self-efficacy.}\n"
    )
    out, _bib, record = ensure_evalue_method_citation(tex, E_VALUE_BIB)
    assert record["inserted"] == 1
    assert "(E-value \\parencite{seed_vanderweele_ding2017} \\val{results.sensitivity.e_value_point}" in out
    assert "self-efficacy \\parencite" not in out


def test_the_citation_follows_the_whole_word() -> None:
    for word in ("E-value's", "E-value-based"):
        tex = "We report the " + word + " bound for the estimate.\n"
        out, _bib, _record = ensure_evalue_method_citation(tex, E_VALUE_BIB)
        assert "the " + word + " \\parencite{seed_vanderweele_ding2017} bound" in out, out


def test_the_citation_stops_at_a_slash_and_stays_out_of_equations() -> None:
    # the second look: "E-value/Rosenbaum" read as citing them for Rosenbaum
    out, _bib, _record = ensure_evalue_method_citation("We report the E-value/Rosenbaum bounds.\n", E_VALUE_BIB)
    assert "the E-value \\parencite{seed_vanderweele_ding2017}/Rosenbaum bounds" in out
    # \\text{} inside math is not prose: no citation inside an equation
    tex = "The bound is $\\text{E-value} = 1.4$ for the estimate.\n"
    out, _bib, record = ensure_evalue_method_citation(tex, E_VALUE_BIB)
    assert "\\parencite" not in out and record["skipped_no_prose_mention"] == 1
