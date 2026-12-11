# EDM-ARS: what the system can do today

*A verified one-page capability statement. Every number below was measured against
this clone (public mirror, tag `pin-2026-08-26`, HEAD `1aeaead`) on 2026-10-31,
or is quoted from a document and marked as such. Where the README and the code
disagree, the code is reported and the disagreement is noted.*

## The pipeline

Input: one curated dataset + an optional research question (or a locked
`--research-spec` JSON). Output: `paper.tex`, `references.bib`, a compiled PDF,
and every intermediate artifact (`research_spec.json`, `data_report.json`,
`results.json`, `review_report.json`, `invariants.json`, `run_status.json`,
`token_usage.jsonl`, `run_cost.json`, `checkpoint.json`).

Six LLM agents — ProblemFormulator → DataEngineer → Analyst → Critic →
OutlineAgent → Writer — plus an optional seventh (Verifier) and an optional
LSAR review gate. A deterministic 12-state machine (`src/context.py:9-31`)
decides control flow; no model chooses the next stage. The run checkpoints
after every stage and supports `--resume`.

**Verification is deterministic and separate from generation.** 47 invariant
codes in `src/invariants.py` (the README's "38" is stale) re-derive the paper's
arithmetic, bind prose numerals to artifacts, check figures and citations, and
look for LaTeX defects that still compile. `src/obligations.py` checks whether
the Writer acted on each Critic instruction. Exactly one code
(`INV_LATEX_NO_PDF`) is release-blocking (`config.yaml:209`); everything else is
recorded, not fatal, because only that one has a measured false-positive rate
(zero over 37 archived manuscripts and four templates).

## Research capability

| Dimension | Today |
|---|---|
| Study types | 5: `prediction`, `causal_soo`, `causal_itr`, `causal_did`, `psychometrics` (`src/pre_critic_checks.py:52`) |
| Estimators | 10 certified method IDs, M1–M10: regression adjustment, PSM, IPW, AIPW/TMLE, causal forest; ITR policy-tree / DR pseudo-outcomes / cross-fit policy value; DiD gap-in-gaps, composition-adjusted, ML heterogeneity |
| Prediction battery | LR, RF, XGBoost, ElasticNet, MLP, stacking; SHAP with per-model explainer selection; SMOTE + ablation |
| Psychometrics | Cronbach α / McDonald ω, CFA, measurement invariance, GRM IRT, DIF, DINA/gDINA — via an R bridge (`src/r_bridge.py`, `r_helpers/`) |
| Datasets | 4 registries: `hsls09_public`, `els_2002`, `did_els_hsls_panel`, `assistments_0910`. **No data ships**; two further Tier-2 drafts exist |
| Certified-but-not-runnable | RD and IV recover truth on simulated data; no curated dataset supplies a running variable or instrument |

## Knowledge injection

70 `SKILL.md` units across four layers (task-type, dataset, methodology,
writing), matched at runtime and injected through a `{{SKILLS}}` placeholder.
**50 of the 70 are tagged `rule_severity: mandatory`** (measured:
`grep -rl 'rule_severity: mandatory' skills --include=SKILL.md | wc -l`), and
mandatory skills bypass both the per-layer cap (`src/skills/matcher.py:140-146`)
and the prompt-size budget (`src/skills/composer.py`).

## Manuscript output

Two LaTeX templates: ACM `sigconf` (`templates/paper_template_v2.tex`) and
APA 7 journal (`templates/paper_template_journal.tex`, `apa7` class). Both
compile clean with the installed TeX Live 2026 toolchain. A deterministic
manuscript linter (`src/manuscript_linter.py`) measures body length against a
mined venue norm and reconciles table numerals and CI intervals against the
run's artifacts — **but only when the review gate runs**.

## Review

LSAR (separate repo, v0.4) scores a compiled PDF on eight dimensions and gates
at the 25th percentile of a venue's published papers. 12 venue criteria files
exist; **4 are calibrated** (EDM P25 6.3, JEDM 5.15, JLA 5.4, AERA_OPEN 6.6);
5 are explicitly `calibrated: false`; AIED/L@S/LAK have no calibration block.
The reviewer currently runs on `deepseek-v4-pro` and reads the first 48,000
characters of the paper; the scoring stage never reads the paper at all — only
the title, the first 500 characters of the abstract, and the top 5 strengths and
weaknesses (`lsar/stage5_scoring/dimensional_scorer.py:110-141`).
The gate ships **off** by default (`config.yaml:215`).

## Cost and time

The README reports one instrumented run: 84 API calls, $0.146 at the rates in
`config.yaml`, 18–46 minutes. **Treat the dollar figure as unverified**: the
configured DeepSeek-flash rates are annotated in `config.yaml` as carried over
from a retired model ID and not checked against the current price list, and
gate/LSAR calls are not metered by this repo. Raw token counts are measured
per call (`token_usage.jsonl`), so cost can be re-derived once rates are
confirmed.

## Execution isolation

Generated analysis code runs in a Docker container with no network. **The
fallback is not opt-in**: when the daemon is unreachable, `src/sandbox.py:521-551`
emits a `RuntimeWarning` and silently runs the generated code in a host
subprocess instead.

## Test suite

	extbf{2,465 tests collected across 103 modules} (measured with
`pytest --collect-only`); a 104th module (`tests/test_arc_p3_p4.py`) requires
`pdflatex` at import time. The suite is offline — provider clients are faked in
`tests/conftest.py`. Stated target: about 2,100 tests; the measured count is
higher.

## What it is not

Not a methodological-research system (no gap discovery, no simulation design,
no theorem track). Not multilevel-aware: students are nested in schools, the
public-use files suppress the design identifiers, and survey weights are
**structurally excluded** by the registry's Tier-3 rules (`^W[0-9]`, `^BRR`,
`STRAT_ID`, `PSU`). Not submittable without a human read: the README's own
limitation says the Writer can still fabricate when a results field is empty.
