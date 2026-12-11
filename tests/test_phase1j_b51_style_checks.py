"""Batch 51.3 (2026-11-21): four refusals for the style pass's rewrites, in the
rewrite contract (class B: new checks).

The contract locks every spelled-out number word, the pronoun "one" included,
and its judge is shown the masked reply, so a style-pass rewrite that removed
the words around a locked "one" passed both: "an informative null for the one",
"a limitation in one.", "with no causal one". On the recorded runs the
paragraph pass damaged about 4.0% of its 1,260 accepted rewrites and the
targeted repair 35 of its 430 (the builder's count,
reviews/n30/b51/style_pass_count.md). validate_rewrite now runs four checks
(src/rewrite_contract.py, style_check_reasons), the final forms of the
builder's replay reviews/n30/b51/replay_checks.py, for the style pass's two
kinds only ("style_pass" and "targeted_repair"); every other caller, the
number rule's direct call among them, is unchanged.

The recorded fixtures are the original and the model's masked reply of named
accepted rewrites (output/<run>/rewrites.json, matched to the run's
style_pass.json record), carried here; the copy holds none of those runs. The
stand-ins say so. The forms were shaped on these same records, so the sound
cases they pass are pins, not evidence of a false-refusal rate. Known
refusals are pinned here: four sound rewrites a reviewer wrote outside the
records, and three recorded attempts outside the replay's lists that the
contract accepted in their runs and the style pass did not apply, sound or
borderline by two readers ("no one assigns it", "with no fixed value of
one-half", "remain unsupported without one"; the batch's diff review, should
1). The number rule's own turn, driven through its real call site with a
reply a check would refuse, still accepts it (could 7). Nothing is written
into a recorded output/ folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import finalize, style_pass
from src import rewrite_contract as rc

CHECK_1 = "style check 1 (a stranded number word): "
CHECK_2 = "style check 2 (a dropped enumeration word): "
CHECK_3 = "style check 3 (a dropped 'than'): "
CHECK_4 = "style check 4 (a lock-forced agreement slip): "


def _judge(original: str, rewritten: str) -> dict:
    return {"claims_added": [], "claims_dropped": [], "claims_strengthened": []}


def _contract(before: str, reply: str, kind: str, mode: str, log_path=None) -> dict:
    """The contract as the style pass calls it, the model's reply given."""
    return rc.rewrite_with_contract(
        before,
        llm_call=lambda masked: reply,
        judge_call=_judge,
        max_attempts=1,
        mode=mode,
        allow_multiset_change=False,
        kind=kind,
        where="test",
        log_path=log_path,
    )


def _style_reasons(result: dict) -> list:
    return [reason for reason in result["rejection_reasons"] if reason.startswith("style check")]


def _typed(before: str, after: str) -> str:
    """A stand-in's reply in masked form: the before's locked tokens as its
    placeholders, any other word as the model would type it."""
    _masked, mapping = rc.protect(before)
    placeholder_of = {token: placeholder for placeholder, token in mapping.items()}
    masked_after, mapping_after = rc.protect(after)
    return rc.PLACEHOLDER_RE.sub(
        lambda match: placeholder_of.get(mapping_after[match.group(0)], mapping_after[match.group(0)]),
        masked_after,
    )


# ---------------------------------------------------------------------------
# The recorded rewrites (original, and the model's masked reply)
# ---------------------------------------------------------------------------

# C51: p1j_r111_ho_pred_college_application_r1 style_pass.json targeted_repair.sentences[10], rewrites.json attempts[87] (kind targeted_repair, mode sentence, attempt 1)
C51_BEFORE = (
    'The interval is therefore an informative null rather than an underpowered '
    'one, and the appropriate reading is that the attitude scales carry no '
    'rank-order information about college application and registration that the '
    'baseline block does not already carry.'
)
C51_REPLY = (
    'The interval is therefore an informative null for the ⟦0⟧, and the '
    'appropriate reading is that the attitude scales carry no rank-order '
    'information about college application and registration that the baseline '
    'block does not already carry.'
)

# C52: p1j_r111_ho_psy_efficacy_calibration_r1 style_pass.json targeted_repair.sentences[2], rewrites.json attempts[54] (kind targeted_repair, mode sentence, attempt 1)
C52_BEFORE = (
    'We report the analysed sample for each group and treat the sparse extremes as '
    'a named limitation rather than a hidden one.'
)
C52_REPLY = (
    'We report the analysed sample for each group and name the sparse extremes as '
    'a limitation in ⟦0⟧.'
)

# C45: p1j_r101_ho_itr_apmath_college_r1 style_pass.json targeted_repair.sentences[9], rewrites.json attempts[93] (kind targeted_repair, mode sentence, attempt 1)
C45_BEFORE = (
    'If the average contrast is modest and the covariates that would drive '
    'targeting (school offerings, counselor practices, student motivation) are '
    'unobserved, a null policy-value gain is the expected result rather than a '
    'surprising one.'
)
C45_REPLY = (
    'A null policy-value gain is the expected result when the average contrast is '
    'modest and the covariates that would drive targeting (school offerings, '
    'counselor practices, student motivation) are unobserved, as in ⟦0⟧.'
)

# C06: p1j_r105_paired_prediction_dropout_v1_r1 style_pass.json paragraphs[0], rewrites.json attempts[16] (kind style_pass, mode paragraph, attempt 1)
C06_BEFORE = (
    'This study asks two questions. RQ1: Do ninth-grade non-cognitive factors — '
    'mathematics self-efficacy, science identity, sense of school belonging, and '
    'school engagement — improve the prediction of high school non-completion '
    'beyond ninth-grade mathematics achievement and socioeconomic status, measured '
    'as the change in discrimination from a nested model on the same held-out '
    'split? RQ2: Is that increment uniform across student sex and race/ethnicity, '
    "and is the full model's discrimination itself uniform across those groups? "
    'The design is a predictive decomposition, not a causal one: all six '
    'predictors are measured in the same ninth-grade wave, so the increment cannot '
    'separate mediation from confounding, and the paper reports it as an increment '
    'in discrimination rather than as an effect of the constructs on completion. '
    'The analysis sample is drawn from the HSLS:09 public-use file, and the '
    'outcome is a derived indicator of high school credential completion observed '
    'at the 2016 update.'
)
C06_REPLY = (
    'This study asks ⟦0⟧ questions. ⟦1⟧: Do ninth-grade non-cognitive factors — '
    'mathematics self-efficacy, science identity, sense of school belonging, and '
    'school engagement — improve the prediction of high school non-completion '
    'beyond ninth-grade mathematics achievement and socioeconomic status, measured '
    'as the change in discrimination from a nested model on the same held-out '
    'split? ⟦2⟧: Is that increment uniform across student sex and race/ethnicity, '
    "and is the full model's discrimination itself uniform across those groups? "
    'The design is a predictive decomposition with no causal ⟦3⟧: all ⟦4⟧ '
    'predictors are measured in the same ninth-grade wave, so the increment cannot '
    'separate mediation from confounding, and the paper reports it as an increment '
    "in discrimination, with no claim about the constructs' effect on completion. "
    'The analysis sample is drawn from the ⟦5⟧ public-use file, and the outcome is '
    'a derived indicator of high school credential completion observed at the ⟦6⟧ '
    'update.'
)

# C50: p1j_r110_ho_pred_college_application_r1 style_pass.json targeted_repair.sentences[16], rewrites.json attempts[66] (kind targeted_repair, mode sentence, attempt 1)
C50_BEFORE = (
    'Calibration is not a technical afterthought here; it is the difference '
    'between a usable probability and a misleading one, a point '
    '\\textcite{seed_van_calster2019} made for predictive analytics generally and '
    '\\textcite{seed_steyerberg2019} developed at book length.'
)
C50_REPLY = (
    'Calibration determines whether a probability is usable or misleading ⟦0⟧, a '
    'point ⟦1⟧ made for predictive analytics generally and ⟦2⟧ developed at book '
    'length.'
)

# C54: p1j_r2_x1mtheff_x4college_r1 style_pass.json targeted_repair.sentences[18], rewrites.json attempts[89] (kind targeted_repair, mode sentence, attempt 1)
C54_BEFORE = (
    'Balance on observables is a necessary condition for the '
    'selection-on-observables design, not a sufficient one, and the diagnostics '
    'reported here say nothing about confounding by variables the adjustment set '
    'does not contain.'
)
C54_REPLY = (
    'Balance on observables is a necessary condition for the '
    'selection-on-observables design and remains insufficient ⟦0⟧; the diagnostics '
    'reported here say nothing about confounding by variables the adjustment set '
    'does not contain.'
)

# R92_P6: p1j_r92_ho_psy_efficacy_calibration_r1 style_pass.json paragraphs[6], rewrites.json attempts[23] (kind style_pass, mode paragraph, attempt 1)
R92_P6_BEFORE = (
    'These commitments fix the reporting the run record. Structural fit is judged '
    'against pre-specified cutoffs rather than inspected after the fact '
    '\\parencite{seed_hu_bentler1999}. Calibration is reported with its full '
    'parameter set and its information curve. Item functioning is judged by an '
    'effect-size rule as well as a significance test, so that a large sample '
    'cannot manufacture a flag from a trivial difference. And the licensing of any '
    'sector comparison is stated explicitly, including the case in which the '
    "available evidence does not license one. The framework's contribution is thus "
    'a set of conditional claims: the scale measures a unidimensional construct '
    'with high discrimination in the middle of the continuum, and statements about '
    'sector differences are bounded by which equivalence questions were actually '
    'tested.'
)
R92_P6_REPLY = (
    'These commitments fix the reporting the run record. Structural fit is judged '
    'against pre-specified cutoffs ⟦0⟧. Calibration is reported with its full '
    'parameter set and its information curve. Item functioning is judged by an '
    'effect-size rule as well as a significance test, so that a large sample '
    'cannot manufacture a flag from a trivial difference. Whether any sector '
    'comparison is warranted is stated explicitly, including the case in which the '
    "available evidence does not support one ⟦1⟧. The framework's contribution is "
    'thus a set of conditional claims: the scale measures a unidimensional '
    'construct with high discrimination in the middle of the continuum, and '
    'statements about sector differences are bounded by which equivalence '
    'questions were actually tested.'
)

# C21: p1j_r1_psy_els_mathse_calibration_r1 style_pass.json paragraphs[10], rewrites.json attempts[16] (kind style_pass, mode paragraph, attempt 1)
C21_BEFORE = (
    'For secondary analysts of ELS:2002, five practices follow. Report the '
    'analytic population as tenth graders enrolled in mathematics who answered the '
    'items, not as all tenth graders. Estimate the measurement model with an '
    'ordinal estimator. Report alpha and omega side by side rather than choosing '
    'one. Do not compare male and female latent means on this scale without first '
    'running the invariance ladder. And treat the RMSEA failure as a known '
    'property of a five-indicator congeneric model rather than as a defect '
    'discovered in one dataset.'
)
C21_REPLY = (
    'For secondary analysts of ⟦0⟧, ⟦1⟧ practices follow. Report the analytic '
    'population as tenth graders enrolled in mathematics who answered the items; '
    'the population is not all tenth graders. Estimate the measurement model with '
    'an ordinal estimator. Report alpha and omega side by side; do not choose ⟦2⟧. '
    'Run the invariance ladder before comparing male and female latent means on '
    'this scale. Treat the RMSEA failure as a known property of a five-indicator '
    'congeneric model; it is not a defect discovered in ⟦2⟧ dataset.'
)

# C25: p1j_r2_ho_cau_apmath_college_r1 style_pass.json paragraphs[11], rewrites.json attempts[58] (kind style_pass, mode paragraph, attempt 1)
C25_BEFORE = (
    'Third, the paper compares five estimators of the same ATT and treats their '
    'divergence as a finding. Regression adjustment with arm-specific outcome '
    'models, propensity-score matching, inverse-probability weighting, augmented '
    'inverse-probability weighting, and a causal forest are each computed on the '
    'same analytic sample. They do not agree. The regression-adjustment estimate '
    'is materially smaller than the matching, weighting and forest estimates, and '
    'the gap is far larger than sampling error. Rather than average the five or '
    'crown one, the paper diagnoses why they diverge and what the divergence '
    'implies for anyone reading a single number from this literature.'
)
C25_REPLY = (
    'Third, the paper compares ⟦0⟧ estimators of the same ATT and treats their '
    'divergence as a finding. Regression adjustment with arm-specific outcome '
    'models, propensity-score matching, inverse-probability weighting, augmented '
    'inverse-probability weighting, and a causal forest are each computed on the '
    'same analytic sample. They do not agree. The regression-adjustment estimate '
    'is materially smaller than the matching, weighting and forest estimates, and '
    'the gap is far larger than sampling error. The paper diagnoses why the ⟦0⟧ '
    'diverge and what that implies for anyone reading a single number from this '
    'literature, without averaging them or crowning ⟦1⟧.'
)

# R111_X4_T0: p1j_r111_x1mtheff_x4college_r1 style_pass.json targeted_repair.sentences[0], rewrites.json attempts[54] (kind targeted_repair, mode sentence, attempt 1)
R111_X4_T0_BEFORE = (
    'First, mathematics self-efficacy as measured here is an observed self-report, '
    'not an assignment that a school or a policy could administer.'
)
R111_X4_T0_REPLY = (
    'Mathematics self-efficacy as measured here is an observed self-report that a '
    'school or a policy could not administer.'
)

# R111_X4_T4: p1j_r111_x1mtheff_x4college_r1 style_pass.json targeted_repair.sentences[4], rewrites.json attempts[58] (kind targeted_repair, mode sentence, attempt 1)
R111_X4_T4_BEFORE = (
    'First, it replaces the associational regression that dominates this '
    'literature with a declared-estimand causal estimate: the ATT is named, the '
    'target population is named, the treatment contrast is spelled out as '
    'above-median versus below-median rather than a one-unit change on a '
    'standardized factor score, and the identification assumption is stated where '
    'the estimate is reported rather than only in a limitations paragraph.'
)
R111_X4_T4_REPLY = (
    'It replaces the associational regression that dominates this literature with '
    'a declared-estimand causal estimate: the ATT is named, the target population '
    'is named, the treatment contrast is spelled out as above-median versus '
    'below-median rather than a one-unit change on a standardized factor score, '
    'and the identification assumption is stated where the estimate is reported '
    'rather than only in a limitations paragraph.'
)

# R105_HSLS_T19: p1j_r105_psy_hsls_matheff_invariance_r1 style_pass.json targeted_repair.sentences[19], rewrites.json attempts[90] (kind targeted_repair, mode sentence, attempt 1)
R105_HSLS_T19_BEFORE = (
    'The second is an extension of the invariance ladder to the intermediate '
    'socioeconomic quintiles, using a design that pools quintiles or uses an '
    'alignment approach rather than the extreme-group contrast adopted here; that '
    'study would settle whether the invariance verdict holds across the full '
    'socioeconomic distribution or is specific to the extremes.'
)
R105_HSLS_T19_REPLY = (
    'Extending the invariance ladder to the intermediate socioeconomic quintiles, '
    'using a design that pools quintiles or uses an alignment approach, would '
    'settle whether the invariance verdict holds across the full socioeconomic '
    'distribution or is specific to the extremes.'
)

# S019: p1j_r104_ho_itr_apmath_college_r1 style_pass.json paragraphs[19], rewrites.json attempts[43] (kind style_pass, mode paragraph, attempt 1)
S019_BEFORE = (
    'The second is a doubly-robust policy tree. The learner estimates the '
    'conditional average treatment effect from an outcome model and a propensity '
    'model and chooses, at each split, the covariate and threshold that maximize '
    'the estimated policy value of the induced assignment. The tree is constrained '
    'to a shallow depth so that the resulting rule is readable by a counselor. The '
    'rule covariates are the five ninth-grade variables named above.'
)
S019_REPLY = (
    'A doubly-robust policy tree estimates the conditional average treatment '
    'effect from an outcome model and a propensity model, then chooses at each '
    'split the covariate and threshold that maximize the estimated policy value of '
    'the induced assignment. Depth is constrained so a counselor can read the '
    'resulting rule. The rule covariates are the ⟦0⟧ ninth-grade variables named '
    'above.'
)

# S002: p1j_r100_ho_itr_apmath_college_r1 style_pass.json paragraphs[24], rewrites.json attempts[50] (kind style_pass, mode paragraph, attempt 1)
S002_BEFORE = (
    'The framework joins two traditions that are usually kept apart. The first '
    'explains why a student enrolls in an advanced mathematics course; the second '
    'specifies what it means to say that a course-taking decision raises a later '
    'outcome and how a rule that recommends the decision can be evaluated. The '
    'first supplies the covariates a ninth-grade rule may use. The second supplies '
    'the quantity the rule is scored on.'
)
S002_REPLY = (
    'The framework joins ⟦0⟧ traditions that are usually kept apart. The first '
    'explains why a student enrolls in an advanced mathematics course and supplies '
    'the covariates a ninth-grade rule may use. The second specifies what it means '
    'to say that a course-taking decision raises a later outcome, how a rule that '
    'recommends the decision can be evaluated, and the quantity the rule is scored '
    'on.'
)

# S015: p1j_r103_ho_itr_apmath_college_r1 style_pass.json paragraphs[24], rewrites.json attempts[29] (kind style_pass, mode paragraph, attempt 1)
S015_BEFORE = (
    'The fourth limitation is inference and design. School identifiers are '
    'suppressed, and the pseudo-school clusters reconstructed from school-level '
    'fingerprints number \\val{data_report.school_reconstruction.n_clusters} '
    'against an expected '
    '\\val{data_report.school_reconstruction.expected_n_schools}, with a mean '
    'cluster size of '
    '\\val{data_report.school_reconstruction.n_students_per_cluster.mean} and a '
    'maximum of '
    '\\val{data_report.school_reconstruction.n_students_per_cluster.max}. Finally, '
    'the design feasibility report recommended a selection-on-observables average '
    'design and marked the targeting design infeasible on registry grounds; the '
    'targeting design was retained because its rule covariates are observable at '
    'decision time and the policy-learning battery is certified, and that tension '
    'is recorded here rather than resolved.'
)
S015_REPLY = (
    'The fourth limitation concerns inference and design. School identifiers are '
    'suppressed, and the pseudo-school clusters reconstructed from school-level '
    'fingerprints number ⟦0⟧ against an expected ⟦1⟧, with a mean cluster size of '
    '⟦2⟧ and a maximum of ⟦3⟧. The design feasibility report recommended a '
    'selection-on-observables average design and marked the targeting design '
    'infeasible on registry grounds. The targeting design was retained because its '
    'rule covariates are observable at decision time and the policy-learning '
    'battery is certified; that tension is recorded here and left unresolved.'
)

# R111_PSY_T11: p1j_r111_ho_psy_efficacy_calibration_r1 style_pass.json targeted_repair.sentences[11], rewrites.json attempts[63] (kind targeted_repair, mode sentence, attempt 1)
R111_PSY_T11_BEFORE = (
    'Reliability is framed accordingly: internal consistency is necessary but not '
    'sufficient, and a coefficient computed from congeneric loadings describes the '
    'scale more faithfully than alpha alone when the items are not tau-equivalent.'
)
R111_PSY_T11_REPLY = (
    'Reliability is framed accordingly: internal consistency is necessary but not '
    'sufficient, and a coefficient computed from congeneric loadings describes the '
    'scale more faithfully when the items are not tau-equivalent.'
)

# S003: p1j_r100_ho_itr_apmath_college_r1 style_pass.json paragraphs[30], rewrites.json attempts[56] (kind style_pass, mode paragraph, attempt 1)
S003_BEFORE = (
    'The conditional average treatment effect surface is estimated over '
    'ninth-grade mathematics achievement and socioeconomic status. The surface is '
    'reported at the 25th, 50th, and 75th percentiles of each moderator. No '
    'conditional-effect claim is made for any stratum with fewer than 30 treated '
    'students, because a conditional effect estimated from a handful of treated '
    'students is dominated by the outcome variation of those students rather than '
    'by a treatment contrast. The lowest achievement quartile falls below that '
    'floor and is outside the claim.'
)
S003_REPLY = (
    'The conditional average treatment effect surface is estimated over '
    'ninth-grade mathematics achievement and socioeconomic status, and is reported '
    'at the 25th, 50th, and 75th percentiles of each moderator. No '
    'conditional-effect claim is made for any stratum with fewer than ⟦0⟧ treated '
    'students: a conditional effect estimated from a handful of treated students '
    'is dominated by the outcome variation of those students, with little '
    'treatment contrast left. The lowest achievement quartile falls below that '
    'floor and is outside the claim.'
)

# C10: p1j_r105_psy_els_mathse_calibration_r1 style_pass.json paragraphs[26], rewrites.json attempts[53] (kind style_pass, mode paragraph, attempt 1)
C10_BEFORE = (
    "The reliability estimates from the three approaches converge. Cronbach's "
    'alpha is \\val{results.measurement_results.P1_ctt.cronbach_alpha}, '
    'omega-total from the factor loadings is '
    '\\val{results.measurement_results.P2_omega.omega_total}, and the graded '
    "response model's marginal reliability is "
    '\\val{results.measurement_results.P4_grm.marginal_reliability}. Three '
    'coefficients computed from different assumptions about the response process '
    "land within a narrow range, which strengthens confidence that the scale's "
    'internal consistency is a property of the items rather than of any one '
    'estimation method.'
)
C10_REPLY = (
    "The reliability estimates from the ⟦0⟧ approaches converge. Cronbach's alpha "
    'is ⟦1⟧, omega-total from the factor loadings is ⟦2⟧, and the graded response '
    "model's marginal reliability is ⟦3⟧. ⟦4⟧ coefficients computed from different "
    'assumptions about the response process land within a narrow range. That '
    "narrow range strengthens confidence that the scale's internal consistency is "
    'a property of the items, holding across ⟦5⟧ estimation methods.'
)

# C05: p1j_r105_ho_psy_interest_identity_invariance_r1 style_pass.json paragraphs[16], rewrites.json attempts[37] (kind style_pass, mode paragraph, attempt 1)
C05_BEFORE = (
    'The framework this study tests has three parts. The first is a claim about '
    'what a scale score means: a score is an estimate of a latent construct on a '
    'metric that the analyst chooses, and a comparison of two group means is a '
    'comparison of two latent means only if both groups share the same construct '
    'definition, the same loading pattern, and the same intercepts. The second is '
    'a claim about the structure of the five items: mathematics interest and '
    'mathematics identity are separable constructs, so the five items form two '
    'correlated factors rather than one affect score. The third is a claim about '
    'the population: the items describe students who were enrolled in a fall 2009 '
    'mathematics course, and every measurement statement inherits that restriction.'
)
C05_REPLY = (
    'The framework this study tests has ⟦0⟧ parts. The first concerns what a scale '
    'score means: a score estimates a latent construct on a metric the analyst '
    'chooses, and a comparison of ⟦1⟧ group means is a comparison of ⟦1⟧ latent '
    'means only if both groups share the same construct definition, the same '
    'loading pattern, and the same intercepts. The second concerns the structure '
    'of the ⟦2⟧ items: mathematics interest and mathematics identity are separable '
    'constructs, so the ⟦2⟧ items form ⟦1⟧ correlated factors with no single ⟦3⟧ '
    'affect score. The third concerns the population: the items describe students '
    'enrolled in a fall ⟦4⟧ mathematics course, and every measurement statement '
    'inherits that restriction.'
)

# R1_ITR_P6: p1j_r1_x1mtheff_itr_r1 style_pass.json paragraphs[6], rewrites.json attempts[19] (kind style_pass, mode paragraph, attempt 1)
R1_ITR_P6_BEFORE = (
    "A further limit is structural. The framework's heterogeneity claim is only as "
    'good as the covariates available at the point of assignment. Three base-year '
    'variables observed in ninth grade are a thin basis for a rule, and the theory '
    'gives no reason to expect a strong signal from them. When the signal is weak, '
    'the learned rule should collapse toward a constant, and the framework '
    'predicts that collapse rather than treating it as a failure of estimation. '
    'The analysis is built to detect it: the share of students the rule treats and '
    'the gain over the best constant rule are the quantities that distinguish a '
    'genuine targeting finding from a rule that has learned to treat nearly '
    'everyone.'
)
R1_ITR_P6_REPLY = (
    "One limit is structural: the framework's heterogeneity claim is only as good "
    'as the covariates available at the point of assignment. The ⟦0⟧ base-year '
    'variables observed in ninth grade are a thin basis for a rule, and the theory '
    'gives no reason to expect a strong signal from them. When the signal is weak, '
    'the learned rule should collapse toward a constant, and the framework '
    'predicts that collapse as an expected outcome. The analysis is built to '
    'detect it: the share of students the rule treats and the gain over the best '
    'constant rule are the quantities that distinguish a genuine targeting finding '
    'from a rule that has learned to treat nearly everyone.'
)

# C13: p1j_r106_ho_pred_college_application_r1 style_pass.json paragraphs[39], rewrites.json attempts[53] (kind style_pass, mode paragraph, attempt 1)
C13_BEFORE = (
    'Thresholded metrics are secondary and use one threshold, '
    '\\val{results.decision_threshold.threshold}, fixed on the validation portion '
    "of the training data by Youden's criterion. At that threshold the XGBoost "
    '(best model) reached a positive-class recall of '
    '\\val{results.all_models.XGBoost.recall}, a precision of '
    '\\val{results.all_models.XGBoost.precision}, and a balanced accuracy of '
    "\\val{results.all_models.XGBoost.balanced_accuracy}. The StackingEnsemble's "
    'balanced accuracy of '
    '\\val{results.all_models.StackingEnsemble.balanced_accuracy} with a recall of '
    '\\val{results.all_models.StackingEnsemble.recall} is an artifact of where the '
    "fixed threshold falls relative to that model's probability distribution, not "
    'a performance claim; its AUC is reported above and its probability scale is '
    'not the one interpreted here.'
)
C13_REPLY = (
    'Thresholded metrics are secondary and use the ⟦0⟧ threshold, ⟦1⟧, fixed on '
    "the validation portion of the training data by Youden's criterion. At that "
    'threshold the XGBoost (best model) reached a positive-class recall of ⟦2⟧, a '
    "precision of ⟦3⟧, and a balanced accuracy of ⟦4⟧. The StackingEnsemble's "
    'balanced accuracy of ⟦5⟧ with a recall of ⟦6⟧ reflects where the fixed '
    "threshold falls relative to that model's probability distribution and carries "
    'no performance claim; its AUC is reported above, and its probability scale is '
    'not the ⟦0⟧ interpreted here.'
)

# The three attempts outside the replay's lists that the checks refuse though
# they read as sound or borderline (the build's replay B; the diff review's
# should 1).
# R2_ITR_A57: p1j_r2_x1mtheff_itr_r1 rewrites.json attempts[57] (kind style_pass, attempt 1, accepted by the contract in the run; not applied by the style pass)
R2_ITR_A57_BEFORE = (
    'The framework also fixes the interpretation of the treatment. Mathematics '
    'self-efficacy is a self-reported attitude measured in the base year, not an '
    'exposure anyone assigns. The contrast between students above and below the '
    'median is therefore an observed between-student difference, and the rule '
    'learned from it describes where that difference is largest. Nothing in the '
    'framework licenses reading the rule as a statement about what would happen if '
    "a school raised students' self-efficacy, and the analysis is framed "
    'accordingly throughout.'
)
R2_ITR_A57_REPLY = (
    'The framework also fixes how the treatment is interpreted. Mathematics '
    'self-efficacy is a self-reported attitude measured in the base year; no one '
    'assigns it as an exposure. The contrast between students above and below the '
    'median is therefore an observed between-student difference, and the rule '
    'learned from it describes where that difference is largest. Nothing in the '
    'framework supports reading the rule as a statement about what would happen if '
    "a school raised students' self-efficacy, and the analysis is framed "
    'accordingly throughout.'
)

# R91_PRED_A54: p1j_r91_ho_pred_college_application_r1 rewrites.json attempts[54] (kind style_pass, attempt 2, accepted by the contract in the run; not applied by the style pass)
R91_PRED_A54_BEFORE = (
    'RQ3. Are the predicted probabilities from the fitted model calibrated well '
    'enough to be interpreted as probabilities at the observed base rate, and what '
    'classification threshold follows from a threshold chosen on the training data '
    'rather than fixed at one-half?'
)
R91_PRED_A54_REPLY = (
    '⟦0⟧. Are the predicted probabilities from the fitted model calibrated well '
    'enough to be interpreted as probabilities at the observed base rate, and what '
    'classification threshold follows from a threshold chosen on the training '
    'data, with no fixed value of ⟦1⟧?'
)

# R94_PSY_A23: p1j_r94_ho_psy_efficacy_calibration_r1 rewrites.json attempts[23] (kind style_pass, attempt 1, accepted by the contract in the run; not applied by the style pass)
R94_PSY_A23_BEFORE = (
    'Measurement invariance testing inherits the same logic. '
    '\\textcite{seed_vandenberg_lance2000} and '
    '\\textcite{seed_putnick_bornstein2016} set out the configural-to-scalar '
    'ladder and the convention of judging each step by change in fit rather than '
    'by the chi-square difference alone, and \\textcite{seed_chen2007} supplied '
    'the change thresholds (a comparative fit index drop no greater than .01 and a '
    'root mean square error of approximation increase no greater than .015) that '
    'most applications now cite. \\textcite{seed_wu_estabrook2016} showed that '
    'identification conditions for ordered-category invariance models are not '
    'equivalent across parameterizations, which complicates the ladder further. A '
    'calibration study that stops short of the ladder, as this one does, must say '
    'so plainly: item-level calibration and differential item functioning '
    'screening are not substitutes for an invariance test, and group mean '
    'comparisons remain unlicensed without one.'
)
R94_PSY_A23_REPLY = (
    'Measurement invariance testing inherits the same logic. ⟦0⟧ and ⟦1⟧ set out '
    'the configural-to-scalar ladder and the convention of judging each step by '
    'change in fit, with the chi-square difference treated as secondary, and ⟦2⟧ '
    'supplied the change thresholds (a comparative fit index drop no greater than '
    '⟦3⟧ and a root mean square error of approximation increase no greater than '
    '⟦4⟧) that most applications now cite. ⟦5⟧ showed that identification '
    'conditions for ordered-category invariance models are not equivalent across '
    'parameterizations, which complicates the ladder further. A calibration study '
    'that stops short of the ladder, as this ⟦6⟧ does, must state that limitation '
    'directly: item-level calibration and differential item functioning screening '
    'do not substitute for an invariance test, and group mean comparisons remain '
    'unsupported without ⟦6⟧.'
)


# ---------------------------------------------------------------------------
# Each check refuses its damaged recorded rewrites
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, before, reply, kind, mode, reason",
    [
        # Check 1, a stranded number word.
        ("C51", C51_BEFORE, C51_REPLY, "targeted_repair", "sentence",
         CHECK_1 + "after an article: 'for the one'"),
        ("C52", C52_BEFORE, C52_REPLY, "targeted_repair", "sentence",
         CHECK_1 + "after a preposition: 'limitation in one'"),
        ("C45", C45_BEFORE, C45_REPLY, "targeted_repair", "sentence",
         CHECK_1 + "after a preposition: 'as in one'"),
        ("C06", C06_BEFORE, C06_REPLY, "style_pass", "paragraph",
         CHECK_1 + "after an adjective that 'no' or a copula opens: 'no causal one'"),
        ("C50", C50_BEFORE, C50_REPLY, "targeted_repair", "sentence",
         CHECK_1 + "after an adjective that 'no' or a copula opens: 'is usable or misleading one'"),
        ("C54", C54_BEFORE, C54_REPLY, "targeted_repair", "sentence",
         CHECK_1 + "after an adjective that 'no' or a copula opens: 'remains insufficient one'"),
        ("R92_P6", R92_P6_BEFORE, R92_P6_REPLY, "style_pass", "paragraph",
         CHECK_1 + "a number word written twice: 'one one'"),
        # Check 2, a dropped enumeration word.
        ("R111_X4_T0", R111_X4_T0_BEFORE, R111_X4_T0_REPLY, "targeted_repair", "sentence",
         CHECK_2 + "the unit's only member lost (the series runs outside the unit): first"),
        ("R111_X4_T4", R111_X4_T4_BEFORE, R111_X4_T4_REPLY, "targeted_repair", "sentence",
         CHECK_2 + "the unit's only member lost (the series runs outside the unit): first"),
        ("R105_HSLS_T19", R105_HSLS_T19_BEFORE, R105_HSLS_T19_REPLY, "targeted_repair", "sentence",
         CHECK_2 + "the unit's only member lost (the series runs outside the unit): second"),
        ("S019", S019_BEFORE, S019_REPLY, "style_pass", "paragraph",
         CHECK_2 + "the unit's only member lost (the series runs outside the unit): second"),
        # Check 3, a dropped "than".
        ("R111_PSY_T11", R111_PSY_T11_BEFORE, R111_PSY_T11_REPLY, "targeted_repair", "sentence",
         CHECK_3 + "a comparative left without its 'than': more"),
        # Check 4, a lock-forced agreement slip.
        ("C10", C10_BEFORE, C10_REPLY, "style_pass", "paragraph",
         CHECK_4 + "a locked 'one' before a plural noun: 'one estimation methods'"),
        ("C05", C05_BEFORE, C05_REPLY, "style_pass", "paragraph",
         CHECK_4 + "a quantifier put before the locked numeral 'one': 'no single one affect'"),
        ("R1_ITR_P6", R1_ITR_P6_BEFORE, R1_ITR_P6_REPLY, "style_pass", "paragraph",
         CHECK_4 + "a capitalised locked number word that no longer opens a sentence: 'the Three'"),
    ],
)
def test_a_damaged_recorded_rewrite_is_refused_by_its_check(
    case: str, before: str, reply: str, kind: str, mode: str, reason: str
) -> None:
    result = _contract(before, reply, kind, mode)
    assert result["accepted"] is False, case
    assert _style_reasons(result) == [reason], case
    assert result["text"] == before


# ---------------------------------------------------------------------------
# The sound rewrites the replay names beside them are accepted (pins)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, before, reply, kind, mode",
    [
        # C21: "Report alpha and omega side by side; do not choose one." (check 1's
        # adjective form left out a verb; "no" or a copula must open the phrase).
        ("C21", C21_BEFORE, C21_REPLY, "style_pass", "paragraph"),
        # C25: "without averaging them or crowning one" (a gerund, not an adjective).
        ("C25", C25_BEFORE, C25_REPLY, "style_pass", "paragraph"),
        # S002: two pairs of "The first ... The second" merged into one pair.
        ("S002", S002_BEFORE, S002_REPLY, "style_pass", "paragraph"),
        # S015: "Finally," dropped; the last member orphans nothing.
        ("S015", S015_BEFORE, S015_REPLY, "style_pass", "paragraph"),
        # S003: "fewer than 30" keeps its "than" while a "rather than" goes.
        ("S003", S003_BEFORE, S003_REPLY, "style_pass", "paragraph"),
        # C13: "use one threshold" made "use the one threshold" (the article
        # variant of check 4 was not taken).
        ("C13", C13_BEFORE, C13_REPLY, "style_pass", "paragraph"),
    ],
)
def test_a_sound_recorded_rewrite_beside_them_is_accepted_pin(
    case: str, before: str, reply: str, kind: str, mode: str
) -> None:
    result = _contract(before, reply, kind, mode)
    assert result["accepted"] is True, (case, result["rejection_reasons"])


@pytest.mark.parametrize(
    "before, after",
    [
        # Stand-ins (none on record): "than" and "to" are left out of check 1's
        # prepositions, so an ordinary numeral at a clause end passes.
        ("Most students took several courses, not a single one.",
         "Most students took more than one."),
        ("The four candidate thresholds were narrowed down until a single threshold remained.",
         "The four candidate thresholds were reduced to one."),
        # A stand-in a reviewer wrote: a comparative replaced, not stranded.
        ("The ensemble is better than the baseline.", "The ensemble outperforms the baseline."),
    ],
)
def test_an_ordinary_numeral_or_a_replaced_comparative_is_accepted_pin(before: str, after: str) -> None:
    result = _contract(before, _typed(before, after), "targeted_repair", "sentence")
    assert result["accepted"] is True, result["rejection_reasons"]


# ---------------------------------------------------------------------------
# Known refusals: sound rewrites a reviewer wrote outside the records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "before, after, reason",
    [
        # Stand-ins written by batch 51's second look (its probe_checks.py), each
        # read as sound there and refused here: the false refusals are as shaped
        # by the records as the catches. In the style pass such a refusal costs a
        # second attempt or keeps the original text.
        ("Several thresholds were possible, but none of them was principled.",
         "Several thresholds were possible, with no principled one.",
         CHECK_1 + "after an adjective that 'no' or a copula opens: 'no principled one'"),
        ("Interest and identity load on two factors rather than one.",
         "Interest and identity load on two factors, not on one.",
         CHECK_1 + "after a preposition: 'not on one'"),
        ("First, the scale is unidimensional. Second, its items are invariant.",
         "To begin, the scale is unidimensional. Second, its items are invariant.",
         CHECK_2 + "member lost while another member still opens a sentence: first"),
        ("The models were fitted as a sequence of nested specifications.",
         "The models were fitted as one series of nested specifications.",
         CHECK_4 + "a locked 'one' before a plural noun: 'one series'"),
    ],
)
def test_a_sound_rewrite_outside_the_records_is_a_known_refusal(
    before: str, after: str, reason: str
) -> None:
    result = _contract(before, _typed(before, after), "style_pass", "paragraph")
    assert result["accepted"] is False
    assert _style_reasons(result) == [reason]


@pytest.mark.parametrize(
    "case, before, reply, reason",
    [
        # Check 4a reads the verb "assigns" after the pronoun "one" as a plural
        # noun: only fourteen verbs in -s are listed.
        ("R2_ITR_A57", R2_ITR_A57_BEFORE, R2_ITR_A57_REPLY,
         CHECK_4 + "a locked 'one' before a plural noun: 'one assigns'"),
        # Check 1 reads the fraction numeral "one-half" after a preposition.
        ("R91_PRED_A54", R91_PRED_A54_BEFORE, R91_PRED_A54_REPLY,
         CHECK_1 + "after a preposition: 'value of one-half'"),
        # Check 1 keys its form by the words before the number: "unlicensed
        # without one" made "unsupported without one" is a new form.
        ("R94_PSY_A23", R94_PSY_A23_BEFORE, R94_PSY_A23_REPLY,
         CHECK_1 + "after a preposition: 'unsupported without one'"),
    ],
)
def test_a_recorded_attempt_outside_the_replay_s_lists_is_a_known_refusal_pin(
    case: str, before: str, reply: str, reason: str
) -> None:
    # A pin of today's checks (they pass on the batch's first build and after):
    # these three were accepted by the contract in their runs and not applied by
    # the style pass, and read as sound or borderline (the build's notes and the
    # diff review). A narrowing of checks 1 or 4 that lets them through will
    # fail here, on purpose: it is a decision, to be recorded.
    result = _contract(before, reply, "style_pass", "paragraph")
    assert result["accepted"] is False, case
    assert _style_reasons(result) == [reason], case


class _ScriptedWriter:
    """Stands in for src.agents.writer.Writer: answers from a script, in order."""

    script: list = []
    prompts: list = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def call_llm(self, prompt: str, **_kwargs) -> str:
        type(self).prompts.append(prompt)
        if not type(self).script:
            raise RuntimeError("the script is empty")
        return type(self).script.pop(0)


def test_the_number_rule_s_own_turn_accepts_a_reply_a_style_check_would_refuse(
    tmp_path: Path,
) -> None:
    # Could 7: the number rule's Writer turn (finalize._make_number_rewriter)
    # is driven through its real call of validate_rewrite, with a reworded
    # sentence that check 1 refuses. The turn passes no style_checks, so the
    # reply is accepted and judged; switched on there, two refusals would make
    # the turn "failed" and the rule would delete the sentence. A stand-in
    # sentence; the scripted Writer answers the reply, then the judge.
    import src.agents.writer as writer_module

    sentence = "A fixed threshold of 0.50 is a convention rather than a principled one."
    start = sentence.index("0.50")
    reply = json.dumps(
        {
            "choices": {"na": "none"},
            "sentence": "A fixed threshold is a convention, with no principled ⟦1⟧.",
        }
    )
    _ScriptedWriter.script = [reply, json.dumps(_judge("", ""))]
    _ScriptedWriter.prompts = []
    ctx = type("Ctx", (), {"output_dir": str(tmp_path)})()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(writer_module, "Writer", _ScriptedWriter)
        rewrite_numbers = finalize._make_number_rewriter(ctx, {}, lambda message: None)
        record = rewrite_numbers(
            sentence,
            [(start, start + 4)],
            [{"offered": [], "equal_value": None, "cut": None}],
            10,
        )
    assert record["outcome"] == "worded", record["reasons"]
    assert record["text"] == "A fixed threshold is a convention, with no principled one."
    assert record["calls"] == 2
    assert rc.style_check_reasons(sentence, record["text"]) == [
        CHECK_1 + "after an adjective that 'no' or a copula opens: 'no principled one'"
    ]
    attempts = json.loads((tmp_path / "rewrites.json").read_text(encoding="utf-8"))["attempts"]
    assert [(item["kind"], item["accepted"]) for item in attempts] == [("number_rule", True)]


# ---------------------------------------------------------------------------
# Who meets the checks
# ---------------------------------------------------------------------------


def test_validate_rewrite_runs_the_checks_only_when_asked() -> None:
    masked, mapping = rc.protect(C51_BEFORE)
    # Off by default: the call every other caller makes is unchanged.
    assert rc.validate_rewrite(C51_BEFORE, masked, C51_REPLY, mapping, mode="sentence") == (True, [])
    ok, reasons = rc.validate_rewrite(
        C51_BEFORE, masked, C51_REPLY, mapping, mode="sentence", style_checks=True
    )
    assert ok is False
    assert reasons == [CHECK_1 + "after an article: 'for the one'"]


@pytest.mark.parametrize("kind", ["style_pass", "targeted_repair"])
def test_the_style_pass_s_two_kinds_are_checked(kind: str) -> None:
    result = _contract(C51_BEFORE, C51_REPLY, kind, "sentence")
    assert result["accepted"] is False, kind
    assert _style_reasons(result) == [CHECK_1 + "after an article: 'for the one'"]


@pytest.mark.parametrize("kind", ["sentence", "consistency", "latex_subset", "rewrite"])
def test_another_caller_s_kind_is_not_checked_pin(kind: str) -> None:
    # A pin (it passes before and after): the kinds the contract's other callers
    # send (src/finalize.py's sentence and consistency rewriters, the LaTeX-subset
    # repair, and the citation-fidelity step's default kind) meet the contract
    # as before.
    result = _contract(C51_BEFORE, C51_REPLY, kind, "sentence")
    assert result["accepted"] is True, (kind, result["rejection_reasons"])


def test_the_checked_kinds_are_the_style_pass_s_two() -> None:
    assert rc.STYLE_CHECK_KINDS == frozenset({"style_pass", "targeted_repair"})


# p1j_r110_x1mtheff_x4college_r1 rewrites.json attempts[0] (kind number_rule,
# accepted): the sentence, its two flagged numbers ("0.176" and "0.940", both
# answered "none") and the Writer's reworded sentence.
NUMBER_RULE_SENTENCE = (
    "Its estimated scores range from 0.176 to 0.940 in the estimation population, and the "
    "treated-only common-support rule discards treated students whose score exceeds 0.95 or "
    "the largest control score."
)
NUMBER_RULE_WORDED = (
    "Its estimated scores span the range observed in the estimation population, and the "
    "treated-only common-support rule discards treated students whose score exceeds "
    "\u27e62\u27e7 or the largest control score."
)


def test_the_number_rule_s_direct_call_is_unchanged_pin() -> None:
    # A pin (it passes before and after): the number rule masks the sentence and
    # calls validate_rewrite directly, without the style checks
    # (src/finalize.py, the Writer's turn), where two refusals would delete the
    # sentence.
    flagged = [
        (NUMBER_RULE_SENTENCE.index(number), NUMBER_RULE_SENTENCE.index(number) + len(number))
        for number in ("0.176", "0.940")
    ]
    masked, mapping, marks = finalize._marks_into_masked(NUMBER_RULE_SENTENCE, flagged)
    assert len(marks) == 2
    assert rc.validate_rewrite(
        NUMBER_RULE_SENTENCE, masked, NUMBER_RULE_WORDED, mapping, mode="sentence"
    ) == (True, [])


# ---------------------------------------------------------------------------
# What a refusal costs, and where it is recorded
# ---------------------------------------------------------------------------


def test_a_refusal_s_reason_reaches_rewrites_json_before_the_judge(tmp_path: Path) -> None:
    log_path = tmp_path / "rewrites.json"
    judged: list = []

    def judge(original: str, rewritten: str) -> dict:
        judged.append(rewritten)
        return _judge(original, rewritten)

    result = rc.rewrite_with_contract(
        C52_BEFORE,
        llm_call=lambda masked: C52_REPLY,
        judge_call=judge,
        max_attempts=1,
        mode="sentence",
        kind="targeted_repair",
        where="paragraph 12 (Method), sentence 3, pattern t_contrast_family",
        log_path=log_path,
    )
    assert result["accepted"] is False
    assert result["text"] == C52_BEFORE
    assert judged == []
    attempts = json.loads(log_path.read_text(encoding="utf-8"))["attempts"]
    assert len(attempts) == 1
    assert attempts[0]["kind"] == "targeted_repair"
    assert attempts[0]["accepted"] is False
    assert attempts[0]["judge"] is None
    assert CHECK_1 + "after a preposition: 'limitation in one'" in attempts[0]["reasons"]


def test_the_paragraph_pass_makes_its_second_attempt_after_a_refusal(tmp_path: Path) -> None:
    # The paragraph pass's own function (src/style_pass.py, unchanged): the
    # first reply is the recorded C06 rewrite, refused; the second is the
    # masked paragraph as it stood, accepted by the judge's empty lists.
    masked, _mapping = rc.protect(C06_BEFORE)
    replies = [C06_REPLY, masked]
    judged: list = []

    def judge(original: str, rewritten: str) -> dict:
        judged.append(rewritten)
        return _judge(original, rewritten)

    log_path = tmp_path / "rewrites.json"
    outcome = style_pass._rewrite_one_paragraph(
        C06_BEFORE,
        llm_call=lambda text: replies.pop(0),
        judge_call=judge,
        cfg={"max_attempts": 2},
        where="paragraph 0 (Introduction)",
        rewrites_path=str(log_path),
    )
    assert outcome["accepted"] is True
    assert outcome["attempts"] == 2
    assert outcome["text"] == C06_BEFORE
    assert judged == [masked]
    attempts = json.loads(log_path.read_text(encoding="utf-8"))["attempts"]
    assert [item["accepted"] for item in attempts] == [False, True]
    assert attempts[0]["kind"] == "style_pass"
    assert (
        CHECK_1 + "after an adjective that 'no' or a copula opens: 'no causal one'"
    ) in attempts[0]["reasons"]
