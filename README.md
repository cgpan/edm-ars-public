# EDM-ARS: Educational Data Mining Automated Research System

EDM-ARS is a multi-agent pipeline that takes a public educational dataset and a research question and produces a compiled LaTeX manuscript: literature retrieved and verified across Semantic Scholar, arXiv, Crossref, and OpenAlex, an analytic sample prepared in a sandbox, estimates from a certified statistical engine, code-built tables and figures, an internal methodological critique, and a machine-checked verification record.

Six LLM agents handle framing, data preparation, analysis planning, critique, outlining, and prose drafting. A deterministic state machine controls execution order, and deterministic post-draft checks hold the finished manuscript against the run's recorded artifacts before release.

> **Version 7 (`v7.0.0`).** Multi-provider per-stage routing (`Claude 5.5` / `DeepSeek Flash` / `Gemini 2.5`) with prompt caching, Display-First figure/table preview & vision audits, deterministic Claim Cards, Stage 1 Methodological Red-Teamer, Adaptive Investigator, Parallel Critic, Best-of-3 Outline Tournament, post-compile PDF falsifier + surgical repair (`Step d3`), Dataset Memory & Scientific KG v2, and a completed Phase 2 ADEMP simulation study (**double cross-family `CLEAN` + calibrated LSAR `6.000`** ≥ AERA Open P25 `5.925`). Five empirical study types plus methodological simulation studies, ten certified estimators, automated unseen-dataset onboarding, 78 composable `SKILL.md` units, and **154** dedicated V7 automated tests. An off-peak all-`deepseek-flash` run (including vision audits and 2-pass Step `d3`) costs about **$0.19** per paper; full-stack Claude 5.5 + Step `d3` achieves `6/6` (100%) release at median **$1.70** per paper (see [Cost](#cost) and [`V7_REPORT.md`](V7_REPORT.md)).

---

## Contents

- [What changed in Version 7](#what-changed-in-version-7)
- [What changed in Version 6](#what-changed-in-version-6)
- [What it can study](#what-it-can-study)
- [How it works](#how-it-works)
- [Verification layers](#verification-layers)
- [Install](#install)
- [Data setup](#data-setup)
- [API keys](#api-keys)
- [Running the pipeline](#running-the-pipeline)
- [The review gate (optional)](#the-review-gate-optional)
- [Cost](#cost)
- [Phase 2 methodological track](#phase-2-methodological-track)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Known limitations](#known-limitations)
- [Credits and citation](#credits-and-citation)

---

## What changed in Version 7

See [`V7_REPORT.md`](V7_REPORT.md) for the full milestone evaluation, Claude 5.5 + DeepSeek Flash benchmark tables, calibrated LSAR results, and Phase 2 Study 1 certification.

- **Multi-provider routing, prompt caching, and section-split writing (`src/agents/provider_resolver.py`, `runs/v7_*.yaml`).** Each pipeline stage independently routes across Anthropic (`claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-opus-5-5`), DeepSeek (`deepseek-flash`, natively multimodal/vision-capable), and Gemini (`gemini-2.5-pro`, `gemini-2.5-flash`). Shared artifact prefixes use cache-ordered blocks, and technical vs. narrative sections can route to separate models.
- **Display-First subgraph and Deterministic Epistemic Compiler (`src/display_subgraph.py`, `src/claim_ledger.py`).** Tables and figures compile and pass vision audits *before* manuscript prose is drafted, freezing exact column schemas and figure metadata (`display_schemas.json`). `src/claim_ledger.py` compiles typed per-section Claim Cards (`claim_ledger.json`) binding exact estimands, denominators, item labels, thresholds, and explicit prohibitions into lean writer prompts.
- **In-loop Micro-Falsifier and post-compile PDF Falsifier Repair Loop (`src/agents/micro_falsifier.py`, `src/pdf_falsifier_repair.py`).** Each drafted section is audited against run artifacts and surgically repaired under `rewrite_contract` token/citation/sentence-case locks, followed by a Cross-Section Sync pass. Inside `finalize_manuscript()`, opt-in **Step `(d3)`** audits the compiled `paper.pdf`, maps rendered quotes back to exact `\val{...}` spans in `paper.tex` via a macro-expanded shadow index, repairs error-level contradictions with automatic rollback on compile failure, and runs before the final release battery.
- **Research Intelligence & Novelty Engine (`src/agents/red_teamer.py`, `src/agents/investigator.py`, `src/certified_probes.py`, `src/agents/parallel_critic.py`, `src/agents/outline_agent.py`).** Adds a Stage 1 Methodological Red-Teamer, an Adaptive Investigator (diagnostics self-heal + bounded certified robustness probes), parallel Methodologist and Substantive Critics, and a Best-of-3 Bradley-Terry Outline Tournament.
- **Dataset Memory, Scientific KG v2, and Phase 2 Methodological Execution (`src/dataset_memory.py`, `src/findings_memory.py`, `src/research/v7_bridge.py`, `src/research/sim_multilevel_fair_cate.py`).** Caches reusable dataset profiles across runs, enforces fail-closed atomic admission to a typed Scientific Knowledge Graph (`FindingsMemory`), and bridges SHA-256-frozen ADEMP simulation studies into the V7 Claim Ledger and falsifier pipeline — demonstrated end-to-end on Phase 2 Study 1 (*Multilevel Fair CATE Estimators Under Cluster Confounding and Informative Cluster Size*, 1,900 replications × 750 cell-arm evaluations + NCES ELS:2002, audited **double cross-family `CLEAN`** on Claude Sonnet 5.5 + DeepSeek Flash and **calibrated LSAR `6.000`** ≥ AERA Open P25 `5.925`).

---

## What changed in Version 6

- **Deterministic analysis engine (`src/analysis_engine.py`, `src/itr_contract.py`, `src/collinearity.py`).** Observational causal runs execute through fixed host implementations: interacted regression adjustment (`M1`, with arm-specific centred covariates averaged over the declared ATT or ATE population, keeping additive `M1_additive` as a labelled sensitivity check), propensity-score matching (`M2`), inverse probability weighting (`M3`), doubly robust AIPW (`M4`), and causal forest CATE (`M5`). The host verifies full-rank design matrices (`design_rank_check.json`) and exact treatment-value counts before estimation. Policy-tree rules (`M6`), cross-fitted policy values and subgroup value tables (`M7`), and the R psychometric battery (`P1-P6`) run under typed contracts.
- **Automated unseen-dataset onboarding (`src/dataset_stage.py`, `src/spss_extraction.py`, `src/registry_resolver.py`, `src/dataset_texts.py`).** Given data files (SPSS `.sav` or `.zsav` with embedded variable labels, value labels, and missing-value declarations, or CSV files) and technical documentation (`.pdf`, `.xlsx`, `.txt`, `.md`), the dataset stage extracts file metadata, verifies model-proposed survey-design claims against quoted documentation passages, and writes a run-scoped `registry.yaml` and `research_spec.json` under a `gen_...` dataset identifier. Runtime text substitution removes HSLS:09-specific rules and cluster assumptions on onboarded datasets (tested on PISA 2022 and TIMSS 2023), and incompatible study designs stop before the first paid model call.
- **Typed numbers, code-built displays, and deterministic assembly (`src/numbers.py`, `src/fact_sheet.py`, `src/fact_position.py`, `src/tables.py`, `src/figure_contract.py`, `src/assembler.py`, `src/rewrite_contract.py`).** Reported statistics enter prose through path-keyed `\val{<artifact.path>}` macros in `numbers.tex`, paired with `fact_sheet.json` and `position_notes.json` (which record each quantity's role, population, split, and bounds). Tables and figures are generated by code from `results.json` and `data_report.json`, with automatic width and orientation fitting (`\small`, `\footnotesize`, sideways tables) and APA 7 font-size and label-collision audits. The Writer emits a restricted LaTeX subset assembled by `src/assembler.py`; post-draft sentence repairs go through `src/rewrite_contract.py` (whole-sentence replacements with locked numeric and citation tokens) and a humanizer-adapted style pass (`src/style_pass.py`).
- **Verified literature and sentence-level citation fidelity (`src/bibliography.py`, `src/reference_resolver.py`, `src/citations.py`, `src/citation_fidelity.py`, `src/literature_quality.py`).** Candidate references are resolved against Crossref, OpenAlex, Semantic Scholar, and arXiv; unverified `@misc` entries are dropped; bibliographies are checked against pre-2022 age and recency bands; and unsupported citations trigger whole-sentence rewriting or removal so orphaned citing verbs cannot remain in the compiled PDF.
- **Cache-ordered prompts, off-peak pricing, and per-run guard (`src/prompt_layout.py`, `src/cost.py`, `src/run_guard.py`, `src/run_outcome.py`).** Shared run artifacts sit in a fixed prefix with deterministic JSON serialization, reaching above 70% prompt-cache hit rates on Writer calls and 45-55% on Critic calls in off-peak batches. `src/cost.py` prices every call at its UTC timestamp's peak or off-peak rate, `src/run_guard.py` stops a run cleanly before passing `cost_budget_usd` ($1.50) or `max_llm_calls` (400), and `src/run_outcome.py` writes a one-page `run_outcome.md` summary at exit.
- **Phase 2 methodological-research scaffolding (`src/research/`, `scripts/freeze_protocol.py`, `docs/PHASE2_GAP_DISCOVERY.md`).** Offline deterministic modules support literature trend scanning, nearest-neighbour `GapMemo` validation, and SHA-256-frozen ADEMP simulation protocols sized from target Monte Carlo standard errors.

---

## What it can study

Each study family covers problem framing, sample construction, estimation, diagnostic checks, display generation, and manuscript assembly.

**Prediction.** Logistic and linear regression, random forest, gradient boosting (XGBoost), elastic net, multi-layer perceptron, stacking ensemble, SHAP feature attribution, class-imbalance correction (SMOTE), probability calibration, and subgroup fairness and calibration audits.

**Causal inference (observational selection on observables).** Interacted and additive regression adjustment, propensity-score matching (PSM), inverse probability weighting (IPW), doubly robust estimation (AIPW / TMLE), causal forest heterogeneous effects (CATE), overlap and covariate-balance diagnostics, and E-value / Rosenbaum sensitivity analyses for unmeasured confounding.

**Causal inference (cross-cohort change over time).** Difference-in-differences (DiD), gap-in-gaps decomposition, composition-adjusted change, machine-learning effect heterogeneity, and placebo and stability probes.

**Individualised treatment rules.** Optimal treatment regimes (ITR) estimating subgroup assignment rules via policy-tree learning, doubly robust pseudo-outcomes, and cross-fitted policy-value and subgroup parity evaluation.

**Measurement and psychometrics.** Classical test theory reliability (Cronbach's alpha), McDonald's omega, confirmatory factor analysis (CFA), graded response models (IRT / GRM), cognitive diagnosis models (DINA and generalised DINA), differential item functioning (DIF), and multi-group measurement invariance (configural, metric, scalar) executed through certified R helpers (see [Install](#install)).

**Certified in simulation without a bundled public dataset:** regression discontinuity (RD) and instrumental variables (IV). Both recover ground-truth parameters on synthetic data, and await a public education dataset supplying a documented running-variable cutoff or valid instrument.

---

## How it works

```
dataset + question (or raw SPSS/CSV + documentation via src.dataset_stage)
        |
        v
  1 ProblemFormulator   research question, variables, literature (S2 + arXiv + Crossref/OpenAlex)
        v
  2 DataEngineer        generated pandas / SPSS extraction -> analytic sample, checked in sandbox
        v
  3 Analyst             typed plan -> deterministic analysis engine + certified estimator battery
        v
  4 Critic              internal review  --REVISE--+
        v                                          |  the cascade re-runs the
  5 OutlineAgent        data-driven outline        |  lowest targeted agent and
        v                                          |  everything downstream
  6 Writer              restricted LaTeX + \val{}  <--+
        v
  assembler & style     deterministic LaTeX assembly, code-built displays, rewrite contract
        v
  review gate           calibrated venue threshold via LSAR (optional)
        v
  verification          deterministic release battery + run_outcome.md
        v
  paper.tex + references.bib + PDF
```

The orchestrator is a twelve-state machine (`INITIALIZED` -> `FORMULATING` -> `ENGINEERING` -> `ANALYZING` -> `CRITIQUING` -> `[REVISING]` -> `WRITING` -> `[REVIEWING]` -> `VERIFYING` -> `COMPLETED` / `INCOMPLETE` / `ABORTED`). Checkpoints are written after each stage so `--resume` continues from the last completed stage.

**Verification.** `VERIFYING` checks the compiled manuscript against `results.json`, `data_report.json`, `fact_sheet.json`, and `numbers.tex`, writing `invariants.json`, `obligations.json`, `finalize.json`, and `run_status.json` beside the paper. Fail-closed release facts (`src/release.py`) block release on missing PDFs, unrecovered LaTeX errors, failed primary analyses, truncated outputs, unresolved references, unverified citations outside the bibliography, display-caption or table overflows, code identifiers in prose, or unreproducible release facts. An optional vision judge (`src/agents/verifier.py`, `verification.judge_enabled`) is off by default.

**Skills.** Methodology rules, dataset conventions, task workflows, figure audits, and writing rules live in 78 `SKILL.md` files under `skills/`. `SkillRegistry` matches applicable skills by stage, task type, and dataset, and injects them through `{{SKILLS}}` placeholders.

---

## Verification layers

Every check below runs as deterministic host code over the run's saved artifacts:

| Layer | What it enforces |
|---|---|
| Preflight and dataset-stage checks | Dataset/spec consistency, design-claim grounding in documentation text, and early refusal of unsupported study designs before paid calls |
| Engineering and rank guards | Treatment-value conservation against raw extraction counts, missing-code masking, and full-rank design verification (`design_rank_check.json`) |
| Pre-Critic and primary-estimate checks | Presence and numerical validity of declared primary estimates and intervals after initial analysis, display retries, and revisions |
| Verdict evaluator | Recomputes the Critic's accept/revise decision from structured issue counts and overrides contradictory model verdicts |
| Typed `\val{}` and fact-sheet binding | Path-keyed macros in `numbers.tex`, generated `booktabs` tables, code-built figures, and role/population notes in `fact_sheet.json` |
| Whole-sentence citation and rewrite contracts | Drops or rewrites entire sentences when citation verification or decimal checks fail, keeping protected macros and math spans intact |
| Release recomputation (`src/release.py`) | Recomputes fail-closed page, table, figure, and bibliography facts from the final files and marks flagged runs `UNVERIFIED` or blocked |

Regression tests in `tests/test_honesty_guards.py` and the `tests/test_phase1*` unit suites pin historical failure modes across all five study types.

---

## Install

```bash
git clone https://github.com/cgpan/edm-ars-public.git
cd edm-ars-public
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 or newer is required.

**LaTeX** is required to compile manuscripts (TeX Live or MiKTeX, with `pdflatex` and `biber` on `PATH`).

**R** is required for the `psychometrics` task type. Install R 4.4+ and:

```r
install.packages(c("lavaan", "mirt", "psych", "semTools", "difR", "CDM"))
```

**Docker** is optional. Generated data and analysis scripts run inside a network-disabled container when `sandbox.enabled: true` (`edm-ars-sandbox:r4`); when disabled (`sandbox.enabled: false` and `allow_host_fallback: true`), execution uses a local subprocess.

```bash
docker build -t edm-ars-sandbox:latest .    # or: docker compose build sandbox
```

---

## Data setup

**No data ships with this repository.** Obtain public-use datasets directly from their distributors under their terms of use.

| Curated dataset | Source | Expected location |
|---|---|---|
| HSLS:09 public-use | <https://nces.ed.gov/surveys/hsls09/> | `data/raw/hsls_17_student_pets_sr_v1_0.csv` |
| ELS:2002 public-use | <https://nces.ed.gov/surveys/els2002/> | `data/raw/els_2002/` |
| ASSISTments 2009-10 | <https://sites.google.com/site/assistmentsdata/> | `data/raw/assistments_0910/` |

The cross-cohort DiD panel (`did_els_hsls_panel`) is built from HSLS:09 and ELS:2002 via `scripts/harmonize_els_hsls.py` once both files are in place. Curated variable registries live in `data_registry/datasets/`.

### Onboarding an unseen dataset (SPSS or CSV)

To run EDM-ARS on a new dataset without writing a registry or specification by hand, point `src.dataset_stage` at the raw data file(s) and documentation:

```bash
python -m src.dataset_stage \
  --files data/raw/timss2023/bsgusam8.sav \
  --docs data/raw/timss2023/TIMSS_2023_User_Guide.pdf \
  --name gen_timss2023_g8_usa_mathconf \
  --question "Evaluate the psychometric properties and gender invariance of the eighth-grade mathematics confidence scale" \
  --out output/my_onboarded_stage \
  --live
```

The stage reads SPSS variable/value labels and missingness declarations via `pyreadstat`, verifies design claims against the documentation text under a bounded stage cap (`<= $0.25`, `<= 6` calls), and emits a run-scoped `registry.yaml` and `research_spec.json` ready for `src.main`. Offline testing without API calls is supported via `--scripted-responses`. For manual draft registries, `scripts/onboard_dataset.py` and `scripts/onboard_new_dataset.py` remain available.

---

## API keys

Keys are read from environment variables or a local gitignored `.env` file (see `.env.example`) and are never stored in the repository.

```bash
export DEEPSEEK_API_KEY="..."           # default provider (llm_provider: deepseek)
export ANTHROPIC_API_KEY="..."          # when llm_provider: anthropic
export OPENAI_API_KEY="..."             # when llm_provider: openai
export SEMANTIC_SCHOLAR_API_KEY="..."   # optional; higher rate limit for literature search
```

Configure the active provider and per-agent model IDs in `config.yaml` under `llm_provider` and `<provider>.models`.

---

## Running the pipeline

```bash
# Validate configuration and exit before any API call
python -m src.main --dataset hsls09_public --dry-run

# Run a prediction study on HSLS:09
python -m src.main --dataset hsls09_public \
  --prompt "Predict postsecondary enrolment from ninth-grade mathematics attitudes"

# Run a locked specification (reads the dataset declared in the spec)
python -m src.main --research-spec runs/fixtures/spec_x1mtheff_x4college.json \
  --output-dir output/my_causal_run

# Run a specification generated by src.dataset_stage
python -m src.main \
  --research-spec output/my_onboarded_stage/research_spec.json \
  --output-dir output/my_onboarded_paper

# Resume an interrupted run from its last checkpoint
python -m src.main --dataset hsls09_public \
  --output-dir output/my_run --resume
```

When `--research-spec` is supplied, the specification's `dataset` field determines the data source; passing a conflicting `--dataset` flag is refused before execution. Resumed runs also verify that the requested dataset matches `checkpoint.json`.

Set the default study family in `config.yaml` (`pipeline.task_type`): `prediction`, `causal_soo`, `causal_itr`, `causal_did`, or `psychometrics`.

Each completed run writes `paper.tex`, `references.bib`, `numbers.tex`, `paper.pdf`, intermediate artifacts (`research_spec.json`, `data_report.json`, `results.json`, `fact_sheet.json`, `review_report.json`, `finalize.json`, `run_status.json`), `pipeline.log`, `checkpoint.json`, token ledgers (`token_usage.jsonl`, `run_cost.json`), and a one-page plain-language summary in `run_outcome.md`.

---

## The review gate (optional)

Compiled manuscripts can be evaluated by **LSAR**, a separate automated reviewer repository that reads the PDF and scores eight dimensions against empirical venue thresholds (passing at or above the 25th percentile of published papers at the target venue).

```bash
export LSAR_HOME=/path/to/LSAR
```

Set `review_gate.enabled: true` in `config.yaml` to activate the gate during runs, or leave `review_gate.enabled: false` to run the deterministic verification battery alone.

---

## Cost

`config.yaml` records off-peak and peak token prices (`pricing.per_million_tokens` and `pricing.peak`, keyed by UTC weekday windows) and per-run guard limits (`pipeline.cost_budget_usd: 1.5`, `pipeline.max_llm_calls: 400`).

Across off-peak V7 evaluation batches (`deepseek-flash`: `0.15 / 0.003 / 0.60` USD per million uncached-input / cached-input / output tokens; `claude-sonnet-5-5`: `2.00 / 0.10 / 10.00`):

| Profile / Quantity | Measured mean (range) |
|---|---|
| V7 All-`deepseek-flash` base pipeline (no Step `d3`, 6 cells) | **~$0.12 / paper** (`$0.09-$0.16`) |
| V7 All-`deepseek-flash` + 2-pass Step `d3` PDF falsifier repair (`runs/v7_deepseek_default.yaml`) | **~$0.19 / paper** (`$0.16-$0.23`, `6/6` released) |
| V7 Claude M2 (`claude-sonnet-5-5` + `claude-haiku-5-5`, 5 cells) | **~$1.20 / paper** (`$1.02-$1.32`, `4/5` falsifier-clean) |
| V7 Claude M4.5 Full-Stack + Step `d3` (`runs/v7_claude_default.yaml`, 6 cells) | **~$1.70 median / paper** (`$1.46-$1.89` across 5 cells, `6/6` released) |
| V6 off-peak DeepSeek 45-cell batch median (max) | ~$0.16-$0.17 (max `$0.25`, 343 calls) |
| Prompt-cache hit share | >70% Writer, ~45-55% Critic |

Every model call writes raw prompt, cached-prompt, and completion token counts with a UTC timestamp to `token_usage.jsonl`. `src/cost.py` computes `run_cost.json` at the rate active at each call's timestamp; an unconfigured model reports `null` and halts `RunGuard` (`src/run_guard.py`) cleanly without recording `$0`. Check `config.yaml` against your provider's current price table before quoting dollar figures.

---

## Phase 2 methodological track

Beside the empirical-paper pipeline, `src/research/` provides offline deterministic scaffolding for methodological simulation studies (see `docs/PHASE2_GAP_DISCOVERY.md`):

- `src/research/scan.py`: queries arXiv (`stat.ME`, `stat.ML`, `stat.AP`, `econ.EM`), Crossref/OpenAlex methodology venues (*Psychometrika*, *JEBS*, *Psychological Methods*, *MBR*, *SEM*, *Journal of Causal Inference*), and Semantic Scholar citation graphs to draft candidate gap tables.
- `src/research/gap_discovery.py`: validates `GapMemo` records, requiring estimands, assumptions, nearest-neighbour `leaves_open` entries, failure conditions, success criteria, kill criteria, and human sign-off (`sign_off == "approved"`) before `may_proceed` becomes true.
- `src/research/protocol.py` and `scripts/freeze_protocol.py`: derive ADEMP Monte Carlo replication counts from target MCSE (`R = ceil(p(1 - p) / MCSE^2)`, e.g., 1,900 replications for 95% coverage at MCSE 0.005) and freeze canonical `.frozen.json` protocols by SHA-256 before any simulation runs.
- `src/research/v7_bridge.py` and `src/research/sim_multilevel_fair_cate.py`: bridge frozen ADEMP simulation outputs into `numbers.tex`, APA tables/figures, `claim_ledger.json`, and `v7_falsifier_check.py`. Study 1 (*Multilevel Fair CATE Estimators Under Cluster Confounding and Informative Cluster Size*, archived under `runs/phase2_study1_multilevel_fair_cate/` and executed via `scripts/v7_phase2_run_study1.py`) ran 1,900 replications across 150 factorial cells × 5 arms plus an unweighted NCES ELS:2002 empirical illustration (`n = 7,151` in `J = 640` schools), passed **double cross-family falsifier audits** (`0E / 1W` Claude Sonnet 5.5 + `0E / 0W` DeepSeek Flash), and cleared **calibrated 3-review All-Sonnet LSAR (`6.000` ≥ AERA Open P25 `5.925`)**.

---

## Repository layout

```
src/                        pipeline and verification source
  agents/                   ProblemFormulator, RedTeamer, DataEngineer, Analyst, Investigator, ParallelCritic, OutlineAgent, Writer, MicroFalsifier, Verifier
  skills/                   runtime SKILL.md matching and prompt composition
  figures/                  display checks and release-fact producers
  ideation/                 advisory idea screening and tournament ranking
  research/                 Phase 2 gap discovery, frozen ADEMP protocols, and multilevel fair CATE simulation engine
  orchestrator.py           twelve-state pipeline state machine
  analysis_engine.py        deterministic causal and psychometric execution engine
  analysis_helpers.py       certified statistical estimators and bootstrap helpers
  certified_probes.py       bounded adaptive robustness probes for Investigator
  claim_ledger.py           deterministic per-section Claim Cards (Epistemic Compiler)
  display_subgraph.py       Display-First table/figure preview compile & vision audit
  pdf_falsifier_repair.py   Step (d3) post-compile PDF falsifier + locked surgical repair
  dataset_memory.py         cross-run dataset profile cache
  findings_memory.py        fail-closed atomic Scientific Knowledge Graph v2
  dataset_stage.py          automated unseen-dataset and documentation onboarding
  spss_extraction.py        SPSS (.sav/.zsav) metadata and missing-code extraction
  numbers.py                typed \val{} macro generation (numbers.tex)
  tables.py                 deterministic booktabs builders and width/orientation planner
  figure_contract.py        code-built figure contracts and rebuild checks
  fact_sheet.py             typed fact roles, populations, and code-written sentences
  assembler.py              deterministic restricted-LaTeX manuscript assembler
  citations.py              citation verification and whole-sentence drop/rewrite
  cost.py & run_guard.py    UTC peak/off-peak token pricing and per-run budget guard
  release.py                fail-closed release decision
agent_prompts/              YAML system prompts for each agent stage
skills/                     78 SKILL.md knowledge units across dataset, methodology, task-type, figures, writing
data_registry/              curated dataset schemas, task templates, venue profiles
templates/                  ACM sigconf and APA 7 journal LaTeX templates
r_helpers/                  certified R scripts for IRT, CFA, omega, DIF, invariance, CDM
runs/                       V7 provider profiles (v7_*.yaml), benchmark fixtures, Phase 2 frozen protocol
scripts/                    onboarding, public-path audit, V7 falsifier/LSAR/gate runners, Phase 2 runners
docs/                       capability summary, venue guidelines, Phase 2 protocol guide
tests/                      offline unit and regression tests (154 dedicated V7 tests)
```

`SPEC.md` defines the inter-agent schemas and architecture contracts. `CLAUDE.md` documents the repository's engineering and coding rules.

---

## Tests

```bash
pytest tests/ -q                       # full offline suite (no live API calls)
pytest tests/ -q -m "not slow"         # skip slow R and Monte Carlo certification gates
pytest tests/ -q -k "not integration"  # skip integration tests requiring local raw CSVs
python -m src.host_selftest            # 10-check deterministic host self-test (<10s)
python scripts/audit_public_paths.py   # verify zero local paths, emails, or credentials
ruff check src/ tests/                 # lint
mypy src/                              # type check
```

Provider clients are faked in `tests/conftest.py`, and `EDM_ARS_FINDINGS_MEMORY` / `EDM_ARS_CACHE_DIR` isolate test runs from `findings_memory/` and `.cache/`. Note that `tests/test_end_to_end.py` and `tests/test_orchestrator.py` exercise full HSLS:09 runs and require `data/raw/hsls_17_student_pets_sr_v1_0.csv` on disk.

---

## Known limitations

- **Semantic prose-to-record errors remain possible on small Writer models.** Deterministic tables, figures, and `\val{}` macros prevent invented table entries, while an inexpensive Writer (`deepseek-flash`) can still misstate cross-record comparisons in prose (such as whether two confidence intervals overlap, the direction of a negative feature weight in Discussion, or an item-level minimum across a battery). Treat every generated manuscript as an unreviewed draft and verify substantive claims against `results.json` and `fact_sheet.json`.
- **Survey weights and multilevel variance are limited by public-use files.** Several public-use releases (such as public HSLS:09) suppress primary sampling units, strata, and school identifiers. Where design-based or multilevel variance cannot be estimated from declared cluster columns, papers report unweighted or pseudo-cluster estimates and must state that scope restriction explicitly.
- **Automated peer-review scores have test-retest variance.** Single-pass LLM review scores vary across runs, so venue gating samples multiple reviews near threshold and gates on the median.
- **Automated idea ranking remains advisory.** Idea-tournament rankings (`src/ideation/`) have not shown predictive validity for downstream manuscript quality and are disabled for live topic selection.

---

## Credits and citation

This project is developed in collaboration with [Claude Code](https://claude.com/claude-code) and agentic coding workflows covering architecture, statistical contracts, verification layers, and test suites.

For the initial system design and methodology, see the technical report:

> **EDM-ARS: An Automated Research System for Educational Data Mining.**
> <https://arxiv.org/pdf/2603.18273>

```bibtex
@techreport{pan2026edmars,
  title={{EDM-ARS}: A Domain-Specific Multi-Agent System for Automated Educational Data Mining Research},
  author={Pan, Chenguang and Zhang, Zhou and Xiao, Weixuan and Yao, Chengyuan},
  institution={arXiv},
  number={arXiv:2603.18273},
  type={Technical Report},
  year={2026},
  url={https://arxiv.org/abs/2603.18273}
}
```

Papers produced by this system carry a fixed author line (`EDM-ARS, AI_Name, Human_Author_Name`) and a Methods disclosure sentence. Replace the two placeholder names with your own in `templates/paper_template_v2.tex` and `templates/paper_template_journal.tex`, and retain the automated-generation disclosure in any derivative publication.

## License

MIT. See [LICENSE](LICENSE).
