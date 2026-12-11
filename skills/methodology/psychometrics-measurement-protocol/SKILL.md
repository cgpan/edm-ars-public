---
name: psychometrics-measurement-protocol
layer: methodology
description: Measurement-study protocol (P1-P6) — decision-rule honesty for invariance/DIF, no group comparisons without scalar invariance, items never imputed, legit-skip population framing; critic rows psy_01-psy_08.
trigger_keywords:
  - psychometric
  - measurement
  - invariance
  - dif
  - irt
  - reliability
  - cfa
  - scale
applicable_task_types:
  - psychometrics
applicable_datasets: []
applicable_stages:
  - ProblemFormulator
  - DataEngineer
  - Analyst
  - Critic
  - Writer
priority: 1
references_skills:
  - r-bridge-execution
resources: []
version: "1.2"
rule_severity: mandatory
---

# Measurement Study Protocol (P1–P6)

## The claims and their decision rules (state the rule with the claim)

| Claim | Rule (verbatim in results AND paper) |
|---|---|
| Reliability | report BOTH Cronbach's alpha (P1) and omega-total (P2); alpha alone is insufficient |
| Structure (P3) | CFA fit judged by CFI/TLI ≥ .95 (adequate ≥ .90), RMSEA ≤ .06, SRMR ≤ .08; MLR robust estimation for 4-point items (ordinality noted as a limitation) |
| Calibration (P4) | GRM for Likert; report discrimination + thresholds + test information + marginal reliability; convergence stated |
| DIF (P5) | flagged iff p_overall < .01 AND McFadden ΔR² ≥ .02 (.05 large — McFadden-scaled bands; certified hit rate 1.0 / false positives 0.0) |
| Invariance (P6) | ladder configural→metric→scalar; a step HOLDS iff ΔCFI ≥ −.01 AND ΔRMSEA ≤ .015 (Chen 2007); report the full ladder table |

| CDM (P7) | `analysis_helpers.psy_cdm(responses_df, q_matrix, attributes, model="compare")` fits DINA AND G-DINA (certified: guess/slip bias < .01): report the comparison block (AIC/BIC both models, LR test, selection). **Single-attribute Q-matrices make the comparison degenerate by construction** (the models coincide) — the helper flags this and retains DINA; the paper states it verbatim. Q-matrix provenance stated (tag-derived = named limitation); mastery claims are population-level prevalence, never individual diagnoses |

## The three structural NEVERs

1. **No group mean comparison without scalar invariance** (or an
   explicitly justified partial-scalar model). If the ladder stopped at
   metric or configural, the paper must say which comparisons are NOT
   licensed — that IS a finding.
2. **Items are never imputed.** FIML (CFA/invariance) and native-NA
   (GRM) handle missingness; DIF models use listwise and report the
   analyzed n. Only all-items-missing rows may be dropped.
3. **A DIF figure names the analysed n it draws.** The DIF model is
   listwise and may run on one subgroup, so its n is not the sample n.
   Record the analysed n of each facet under
   `results.measurement_results.P5_dif.<group>.n` and pass
   `dif_record=results["measurement_results"]["P5_dif"]` to `dif_dotplot`.
   Restrict to the compared levels through the helper
   (`psy_dif(items_df, group, levels=[...])`), not by pre-filtering and
   overwriting `n`: the helper's n and groups table describe the listwise
   rows the models actually analysed. NEVER assign `dif["n"]` after the
   helper returns - round-2 psy_hsls did (`dif["n"] = len(sub_items)`) and
   the released paper printed 7,977 in the text and 7,694 in the figure
   note for the same SES facet.
   The helper derives each facet's n from the recorded analyses itself and
   writes it into the note and sidecar; NEVER hand-assemble `facet_ns` from
   the analytic n or the group-sum n (the round-1 psy_hsls figure recorded
   n = 19,125 for both facets where the recorded analyses used 18,472 and
   7,694). A note that quotes the sample n beside a DIF plot is a false
   display note.

## Population honesty (PSY-01)

Item missingness from "legitimate skip" codes means the student was not
enrolled in the subject — the analytic population is *enrolled
students*, and every measurement claim is about that population. The
question, results, and limitations all say so.

## Execution contract

All estimation through `analysis_helpers.psy_*` wrappers (see
r-bridge-execution). Reverse-keyed items are recoded exactly once, by the
DataEngineer when it writes `items_analytic.csv` (max_code + 1 − x, per
the registry item bank); code then checks every reverse-keyed item's
direction and records it in `data_report.reverse_coding`. Analysis code
uses the items as `items_analytic.csv` holds them and NEVER recodes them
again: a second recode flips them back (1i ho_psy_interest r2/r3 loaded
the two reverse-keyed items at −.735/−.786, alpha .053). Grouping
variables with >2 levels: DIF uses the two largest levels (named);
invariance uses all levels with n ≥ 500 per group, else the two largest.

## Critic rows (walk every one)

| ID | Item | Severity | Check |
|---|---|---|---|
| `psy_01` | Wrappers used, no raw R / hand-rolled models | critical | Analyst code imports analysis_helpers and calls psy_*; no Rscript/subprocess/sklearn factor hacks. |
| `psy_02` | Decision rules stated verbatim | critical | Every DIF/invariance claim carries its rule (effect band; ΔCFI/ΔRMSEA); p-value-only claims are a violation. |
| `psy_03` | Group-comparison license respected | critical | `group_mean_comparison_permitted` consistent with the ladder result; no mean comparison in the paper without it. |
| `psy_04` | Items never imputed | critical | No imputer touched item columns; missingness reported per item. |
| `psy_05` | Population framing (PSY-01) | major | Legit-skip missingness → enrolled-population claims, stated in question + limitations. |
| `psy_06` | Alpha AND omega | major | Both present; omega from the CFA loadings. |
| `psy_07` | Ladder table complete | major | All fitted steps with deltas reported, not just the verdict. |
| `psy_08` | Ordinality limitation | minor | MLR-on-4-point-items noted; categorical estimation named as future work. |
| `psy_09` | CDM Q-matrix provenance + filters | critical | P7 runs: Q-matrix source stated; original==1 + first-attempt + tag filters applied (log datasets); scope floors reported. |
| `psy_10` | No individual diagnosis claims | critical | CDM mastery reported as prevalence/profiles, never "student X has mastered". |
