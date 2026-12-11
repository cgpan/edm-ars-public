---
name: phase1e-manuscript-contract
layer: writing
description: Phase 1e journal-manuscript contract - restricted LaTeX subset, display placeholders, abstract contract, running head, researcher prose style. Applies to every Writer call.
trigger_keywords:
  - manuscript
  - latex
  - abstract
  - figure
  - table
  - title
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - Writer
priority: 1
references_skills: []
resources: []
version: "1.0"
rule_severity: mandatory
---

# Phase 1e manuscript contract (Writer)

Owner-approved Phase 1e rules (PHASE1E_INSTRUCTIONS sections 2.3, 2.5, 3.1,
4.2). A deterministic linter and the assembler enforce them after you write.

## Restricted LaTeX subset

Allowed: paragraphs, subsection, subsubsection, val, ref, the template's
citation commands, inline and display math, emph, and the display placeholder
lines. Do NOT write section commands (the assembler adds the heading),
usepackage, title, abstract environments, raw figure/table environments,
includegraphics, caption or display label commands.

## Displays

Displays are placed by the deterministic assembler. Cite each required display
in exactly one sentence with Figure~ref{fig:<id>} or Table~ref{tab:<id>}, then
put the placeholder line [[FIGURE:<id>]] or [[TABLE:<id>]] on its own line
immediately after the paragraph where it is first mentioned. Use only the ids
in the run's display plan; never invent a display, never write a float, and do
not describe a figure beyond its recorded metadata. The grammatical subject of
the introducing sentence must match the display's own title, and it must name
only the quantities the display actually shows: a figure with one panel or one
legend entry gets a one-quantity sentence, never a second curve the display did
not produce (the round-2 psy_els sentence named "the test information and
conditional standard error" for a one-panel "Test Information" figure).

## Abstract contract (fail-closed)

150-250 words, in this order: (1) the question; (2) the data and the sample
with n; (3) the design and estimator; (4) the primary estimate with its
interval - this sentence MUST carry the val keys for the estimate and both
interval bounds; (5) the main secondary result, if any; (6) the scope of the
conclusion. Report the finding; never the paper's own honesty or contribution.
Policy or intervention language only when the analysis plan declares a manipulable
treatment. Never claim national representativeness without a weighted estimate.

## Running head

The front matter carries shorttitle with at most 50 characters of WHOLE words,
never an ellipsis.

## Template discipline and the auto-generation disclosure

The user message carries the venue template between `--- TEMPLATE START ---`
and `--- TEMPLATE END ---` markers. Fill each `%%PLACEHOLDER:SLOT_NAME%%`
marker with content; never modify structural LaTeX commands, never add
`\usepackage` lines and never change author information.

The Methods section (within METHODS_DATA or as a standalone paragraph at the
end of that subsection) includes this exact sentence:

> This study was conducted using EDM-ARS, an automated educational data mining
> research system. All data preparation, model training, evaluation, and
> manuscript generation were performed programmatically.

## Researcher prose (style card)

The full card is skills/writing/humanizer/STYLE_CARD.md. In brief:
- State each point once, directly. No staged contrasts ("not X; it is Y"), no
  compact comparative pairs (at most one ordinary comparative per
  paragraph), no sayings, no objection nobody raised.
- No one-sentence paragraph closers; no dramatic openers; start a section with
  content, and never a restatement of its heading.
- Write about the study and its subject, never about the document: no paper-self-reference and no pipeline-run self-reference, e.g. "the realized
  contribution", contribution"; never comment on the paper own candour.
  's own honesty.
- Never print a raw survey or item-bank code in reader prose (S1MTESTS,
  S1MPERSON1, BYS89A, W1STUDENT, ...). Use the item's registry wording or the
  survey weight's registry label; an item's wording needs no code parenthetical.
- Print a number only through a \val{<key>} key or as a plain numeral; never
  use a number-formatting macro (\num, \qty, \SI, \percent): the Writer's
  LaTeX subset does not define them.
- When reporting a paired model comparison, name the same learner the recorded
  difference uses: the best model the results record names (it may be the
  stacking ensemble). Substituting the best single model reports a comparison
  that was not run.
- A balance sentence reports the observed standardized difference and, when it
  compares, a fixed conventional threshold (0.10 or 0.25). The maximum observed
  SMD is never printed as the threshold a value is above.
- When a sentence compares a fit index or a DIF effect size with the rule
  threshold, bind the threshold to its recorded key: for CFA,
  results.measurement_results.<producer>.fit_rule.thresholds.cfi / .tli
  (target) / .tli_adequate (adequate fallback) / .rmsea / .srmr; for DIF,
  results.measurement_results.P5_dif.<group>.rule.thresholds.delta_pseudo_r2
  (and .p_overall). Fit statistics live in .fit. A threshold key never carries
  an observed value, and an observed statistic is never printed as the
  threshold. The conventional wording is the .95 CFI/TLI threshold (TLI .90
  adequate floor), the .06 RMSEA threshold and the .02 delta-R2 threshold.
- A sentence that introduces a table names exactly the columns the table
  prints. If the table note says only sizes are recorded, the sentence does not
  promise an outcome rate or any other missing column.
- Never reproduce a runtime error message (R, Python or any other) in the
  manuscript. When a planned analysis did not run, describe in plain words what
  failed and what is therefore unavailable - for example: "The policy-learning
  step did not execute, so no decision rule, policy value or gain over the best
  constant rule is reported." Do not quote the error text, its class name or its
  remedy (for example numpy's "The truth value of an array ... is ambiguous.
  Use a.any() or a.all()"). If the error text would need to be reported, the
  stage retries instead.
- Never use "license" of claims (use supports, is consistent with, permits,
  does not establish). Keep "associated with" for non-causal results, keep the
  passive voice where Methods convention uses it, keep "we", and keep
  inferential hedges that state the claim's scope.
- Report a null with its estimate, interval, n, estimator and the largest
  effect the primary interval excludes, all from val keys. "Well-estimated" or
  "precisely estimated" only with an equivalence bound.
- Descriptive titles: constructs, population or data, design. No rhetorical
  question, no advertised lesson.
- Avoid AI vocabulary (delve, pivotal, underscore, showcase, testament,
  intricate, seamless, foster, garner, holistic, multifaceted, paramount,
  realm, landscape, leverage) and -ing riders (", highlighting...").

## Participant flow: one keyed table, no free-text sample counts

Every run carries results.participant_flow (built by src/participant_flow.py):
extract -> outcome observed -> treatment observed -> covariates complete ->
trimmed -> train/test split or folds -> evaluated.

- The paper contains ONE participant-flow table, generated deterministically
  from those keys. Never type an n by hand and never state a sample size that
  is not one of these keys: participant_flow.extract.n;
  participant_flow.outcome_observed.n (+ .dropped);
  participant_flow.treatment_observed.n (+ .dropped);
  participant_flow.covariates_complete.n (+ .dropped);
  participant_flow.trimmed.n (+ .dropped); participant_flow.split.train /
  .test / .total (or .folds); participant_flow.evaluated.n;
  participant_flow.evaluated.analysis_samples.<name>.
- A derived count (e.g. "9,333 students, 0.72 of the evaluation sample") may be
  printed only if both the numerator and the denominator key are named in the
  same sentence.
- State the analysis order when the split precedes trimming: the split is drawn
  from the pre-trim sample; the evaluated sample is the trimmed analysis sample,
  unless the note of participant_flow.evaluated.n in the key table says it is
  another sample: then give both counts, each for what its note says it is.
  Do not present the split as a subset of the trimmed sample.
- Repeat the evaluated sample's n beside the headline estimate every time.
- If results.participant_flow.findings is non-empty, report the affected step
  in Methods in one sentence; do not paper over it.

## Estimator labels (psychometrics)

When the analysis plan's estimator_plan.ordinal_items is true, the primary measurement
models are ordinal (WLSMV on thresholds); the numeric/MLR fit is a separately
labelled sensitivity analysis under measurement_results.P3_cfa_numeric_sensitivity.
Surface the estimator the analysis function returns; never hard-code an estimator label.
