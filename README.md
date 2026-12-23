# QMARS: Quantitative Methods Automated Research System

QMARS (evolved from **EDM-ARS `v7.0.0`** through **QMARS `v8.0.0`--`v12.0.0`**) is a unified tri-track multi-agent research system for **empirical secondary-data studies**, **quantitative methodological studies**, and **PRISMA 2020 / APA MARS meta-analyses & research syntheses** with end-to-end **W3C PROV-O + RO-Crate 1.1 cryptographic lineage**, **computer-algebra `SymPy` symbolic proof verification**, **deterministic `PyMuPDF` vector visual-geometry auditing**, and **venue-corpus parity + 3-referee adversarial `R&R` revision**. Through a single unified kernel (`qmars/kernel/`) and CLI (`python -m qmars` or `qmars`: `discover | confirm | extract-effects | confirm-coding | run | run-loop | compare-venues | verify-theory | revise-rr | ingest-venue | verify-pipeline | status | spawn-methods | empirical | onboard`), QMARS discovers open empirical, methodological, or research-synthesis gaps across live academic APIs (arXiv, Crossref, OpenAlex, Semantic Scholar — including automatic author-year anchor lookup and preprint/journal metadata unification), pauses for interactive human confirmation by default (`--hands-off` opt-in), freezes a tamper-evident design lock (`frozen_protocol.json`, `frozen_empirical_design.json`, or `frozen_meta_protocol.json`), executes Docker/sandbox-isolated statistical engines, 3-engine CRAN meta-analysis suites (`metafor`, `metadat`, `clubSandwich`, `lavaan`, `netmeta`, `weightr`), single-process CRAN R batch estimators (`lme4`, `clubSandwich`, `survey`, `lavaan`, `mice`, `metafor`), and `R = 1,900` Monte Carlo benchmarks on local CPU, chains every reported `\val{}` macro back to generating code and input data (`macro_lineage.json`), and certifies compiled PDFs via `claude-sonnet-5-6` / `claude-sonnet-5-5` falsifiers, calibrated 7-D review gates, strict `10.00 / 10` venue parity (`compare-venues --strict`), and offline `verify-pipeline` + `verify-theory` checks over either the paid Anthropic/DeepSeek APIs or the `$0`-billed personal subscription Claude Code CLI (`CLAUDE_BACKEND=cli`).

> **Version 12 (`v12.0.0` — First-Class Meta-Analysis & Quantitative Research Synthesis: 3-Engine CRAN Suite, PRISMA/MARS Governance, Sealed `QMAR v2.0.0` Subprocess Gatekeeper & Live `$0.00` Subscription-CLI Flagships).** Adds first-class `--track meta_analysis` substantive research synthesis (`pairwise_che`, Two-Stage `masem` via `metafor::rcalc` + `lavaan` WLS, and frequentist multi-arm `nma` via `netmeta`) alongside `--track methodology` meta-analytic Monte Carlo batch estimators (`metafor_che_cr2`, `metafor_3level_reml`, `metafor_naive_uni_hksj`, `metafor_3psm`, `metafor_pet_peese`), 7 Tier-1 `CRAN::metadat` synthesis dataset contracts + `qmars onboard --meta-table <csv/xlsx>` + zero-hallucination dual-pass full-text PDF extraction (`src/meta_pdf_extractor.py`, `prisma_flow.json`, `extraction_audit.json`, `qmars confirm-coding`), certified effect-size calculus with cluster-RCT ICC adjustment and polarity harmonization (`src/meta_effect_calculus.py`), `frozen_meta_protocol.json` SHA-256 locks and 2 new `SymPy` propositions (`7 -> 9`), 4 `\val{}`-locked synthesis `booktabs` tables and 4 vector PDFs (PRISMA 2020 flow, Forest plot with outer **95% Prediction Interval whiskers** & `M > 40` appendix pagination, Contour-Enhanced Funnel / NMA / MASEM plot, and 4-Method Bias & `\rho`-Sensitivity plot), pure-ASCII venue contracts for `PSYCHOLOGICAL_BULLETIN`, `REVIEW_OF_EDUCATIONAL_RESEARCH`, and `RESEARCH_SYNTHESIS_METHODS`, `127` canonical seminal citations, 5 `CLM_META_*` Claim Cards, 7 runtime synthesis skills (`94` acyclic skills), an internal 7-D Meta-Analysis Review Gate + 3-Referee synthesis `R&R` personas, and external black-box subprocess integration with **QMAR `v2.0.0`** (`python -m qmars qmar-gate`, sealed Five-Gate non-compensatory editorial veto + two-sided Many-Facet Rasch calibration across 6 Wave-1 flagship venues) — certified live at **`$0.0000` billed** (`runs/v12_qmars_claude_cli_sonnet_haiku.yaml`) with **`10.00 / 10` strict internal venue parity (`0` errors, `0` warnings)**, `CLEAN` `--text-mode` falsifiers (`0` errors), `0` `PyMuPDF` visual errors, and transparent pre- vs. post-remediation blind **QMAR `v2.0.0`** external gatekeeper diagnostics on both *Psychological Bulletin* and *Research Synthesis Methods* (`40` cells x `R = 1,900` + `4PSM-CR` / `CHE-PET-PEESE-CR2` / `K = 15` `3PSM-Boot` extensions; see [`V12_REPORT.md`](V12_REPORT.md), [`V11_REPORT.md`](V11_REPORT.md), [`V10_REPORT.md`](V10_REPORT.md), [`V9_REPORT.md`](V9_REPORT.md), [`V8_REPORT.md`](V8_REPORT.md), and [`V7_REPORT.md`](V7_REPORT.md)).

---

## Contents

- [What changed in Version 12 (QMARS v12.0.0)](#what-changed-in-version-12-qmars-v1200)
- [What changed in Version 11 (QMARS v11.0.0)](#what-changed-in-version-11-qmars-v1100)
- [What changed in Version 10 (QMARS v10.0.0)](#what-changed-in-version-10-qmars-v1000)
- [What changed in Version 9 (QMARS v9.0.0)](#what-changed-in-version-9-qmars-v900)
- [What changed in Version 8 (QMARS)](#what-changed-in-version-8-qmars)
- [What changed in Version 7](#what-changed-in-version-7)
- [What changed in Version 6](#what-changed-in-version-6)
- [What it can study](#what-it-can-study)
- [How it works](#how-it-works)
- [Verification layers](#verification-layers)
- [Install](#install)
- [Data setup](#data-setup)
- [API keys and subscription Claude CLI backend](#api-keys)
- [Running the pipeline](#running-the-pipeline)
- [The review gate (optional)](#the-review-gate-optional)
- [Cost](#cost)
- [Quantitative-methods track (primary)](#quantitative-methods-track-primary)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Known limitations](#known-limitations)
- [Credits and citation](#credits-and-citation)

---

## What changed in Version 12 (QMARS v12.0.0)

See [`V12_REPORT.md`](V12_REPORT.md) for the complete M0-M6 architecture details, 3-engine CRAN synthesis suite, PRISMA 2020 / APA MARS governance, and `$0.00` live subscription-CLI certification results on *Psychological Bulletin* and *Research Synthesis Methods*.

- **Dual Zero-Hallucination Input Regimes & 7 Tier-1 `CRAN::metadat` Synthesis Contracts (`data_registry/datasets/meta_*.yaml`, `src/meta_onboard.py`, `src/meta_pdf_extractor.py`).** Supports curated/onboarded structured effect-size & correlation tables (`qmars onboard --meta-table <csv/xlsx>`) and PRISMA 2020 full-text PDF extraction (`prisma_flow.json` integer conservation + `extraction_audit.json` `{pdf_sha256, page, table_or_verbatim_quote}` provenance gated by `qmars confirm-coding`, forbidding abstract-only guessing).
- **Certified Effect-Size Calculus, Polarity Guard & 3-Engine Pure-CRAN Synthesis Suite (`src/meta_effect_calculus.py`, `r_helpers/meta_analysis_engine.R`, `src/meta_analysis_engine.py`, `r_helpers/cran_batch_estimators.R`).** Cross-checks effect-size conversions ($d, g, d_{\text{ppc2}}$, cluster-RCT ICC variance adjustment, Fisher's $z \leftrightarrow r$, $\ln\text{OR}, \ln\text{RR}, \text{RD}, \ln\text{HR}$) and `OutcomePolarityHarmonizer` across Python and `metafor::escalc`, powering Engine 1 (3-level CHE REML + `clubSandwich` CR2 Satterthwaite RVE, 95% Prediction Intervals, and 4-method publication-bias triangulation), Engine 2 (Two-Stage MASEM via `metafor::rcalc` + `lavaan` WLS), Engine 3 (Frequentist multi-arm NMA via `netmeta`), and batch Monte Carlo wrappers (`metafor_che_cr2`, `metafor_3level_reml`, `metafor_naive_uni_hksj`, `metafor_3psm`, `metafor_pet_peese`).
- **Protocol SHA-256 Lock, `SymPy` Meta-Analysis Propositions (`7 -> 9`), and PRISMA/Forest/Funnel Vector Displays (`qmars/meta_analysis.py`, `src/research/symbolic_proof_verifier.py`, `src/meta_displays.py`).** Chains `frozen_meta_protocol.json` into `verify-pipeline`, proves SMD variance-estimate covariance (Pustejovsky-Rodgers modified precision) and dependent-outcome variance deflation ($1 + (m-1)\rho$) in `SymPy`, and renders 4 `\val{}`-locked `booktabs` tables + 4 `PyMuPDF`-verified vector PDFs (including 95% PI forest whiskers and automatic `M > 40` appendix pagination).
- **Synthesis Venues, 127-Work Seminal Citation KB, `CLM_META_*` Claim Cards, 7 Runtime Skills, 7-D Meta-Analysis Review Gate & Sealed `QMAR v2.0.0` External Gatekeeper (`data_registry/venues/`, `src/meta_claim_cards.py`, `src/research/meta_review_gate.py`, `src/review_gate.py`, `qmars/rr_loop.py`).** Adds `PSYCHOLOGICAL_BULLETIN`, `REVIEW_OF_EDUCATIONAL_RESEARCH`, and `RESEARCH_SYNTHESIS_METHODS` (`20` target journals total), expands canonical seminal citations to `127` pure-ASCII works with domain-scoped filtering, compiles 5 `CLM_META_*` Epistemic Claim Cards, registers 7 acyclic synthesis `SKILL.md` units (`94` total), enforces 3-decimal `SIM_METRIC` / 4-decimal `SIM_MCSE` macro precision, and wires **QMAR `v2.0.0`** (`python -m qmars qmar-gate`) strictly as a sealed external subprocess evaluator across all 3 tracks.

---

## What changed in Version 11 (QMARS v11.0.0)

See [`V11_REPORT.md`](V11_REPORT.md) for the complete M1-M6 + L0-L5 architecture details, `10 / 10` venue parity certification matrix, and subscription-CLI (`CLAUDE_BACKEND=cli`) live evaluation scorecard.

- **Pre-Freeze Micro-Benchmarker, Python AST Protocol-Code Fidelity Gate, and Batch CRAN R Executors (`src/research/protocol_fidelity.py`, `r_helpers/cran_batch_estimators.R`).** Benchmarks candidate estimator timing/stability (`R_probe = 8`) before protocol SHA-256 lock-in, parses `generated_sim.py` via Python `ast` to reject silent shortcut approximations or cell truncation, and executes official CRAN packages (`lme4::lmer`, `clubSandwich::vcovCR(type="CR2")`, `survey::svyglm`, `lavaan::sam`, `mice::mice`) across full replicate batches in a single `Rscript` call (`~50x` faster than per-replicate R startup).
- **2D Faceted Small-Multiples Graphics and `$0` `PyMuPDF` Vector Visual-Geometry Gate (`src/research/faceted_displays.py`).** Factors crossed factorial designs (`12`--`100` scenarios) into 2D `Row x Col` conditioning lattices plotting 100% of evaluated cells with `95% +- 1.96 * MCSE` bands, audited directly as vector PDFs via `PyMuPDF` (`audit_pdf_visual_geometry`) for text bounding-box collisions, page-edge clipping, raw `snake_case` leaks, and caption-vs-plotted count mismatches.
- **`SymPy` Computer-Algebra Symbolic Proof & Asymptotic Bias Verifier (`src/research/symbolic_proof_verifier.py`, `python -m qmars verify-theory`).** Proves 7 built-in quantitative-methodology propositions in `SymPy` (ICS IATE-CATE divergence, Croon attenuation correction, exact finite-$T$ Nickell AR(1) within-bias, DuMouchel-Pfeffermann informative weight variance crossover, Cinelli-Hazlett omitted-variable bounds, hierarchical conformal exchangeability, and $L_2(P_W)$ variational dual fair-CATE projection), executes study-specific `verify_theory.py` scripts, and links `symbolic_proof_report.json` into W3C PROV.
- **3-Table Empirical Heterogeneity/Placebo Suite, 3-Referee Adversarial `R&R` Engine, PDF Venue Ingester, and Author-Year Anchor Retrieval (`src/empirical_causal_designs.py`, `qmars/rr_loop.py`, `qmars/venue_ingest.py`, `src/research/live_scan.py`).** Adds `\val{}`-locked `Table 3` subgroup moderation (BH-FDR $q$-values) + pre-exposure placebo falsification + `HSLS:09` pseudo-school fingerprint clustering (`G = 935`), 3-Referee + Associate Editor `revise-rr` surgical section revisions + `RESPONSE_TO_REVIEWERS.pdf`, zero-shot PDF corpus venue ingestion (`ingest-venue`, onboarding `JEM` and `JREE`), full-title auto-venue resolution, and automatic author-year anchor lookup (`Author et al. (YYYY)`) across Crossref, Semantic Scholar, and OpenAlex.

---

## What changed in Version 10 (QMARS v10.0.0)

See [`V10_REPORT.md`](V10_REPORT.md) for the empirical venue-corpus distribution tables (`data_registry/venue_norms_v10.yaml`), two-tier bibliography engine, and closed-loop parity results.

- **Deterministic Venue-Corpus Parity Comparator & Closed-Loop Repair (`src/research/venue_parity.py`, `qmars/venue_loop.py`, `python -m qmars compare-venues | run-loop`).** Evaluates any manuscript bundle at `$0` API spend against venue-specific corpus norms (word count, section structure, equation density, reference counts, seminal method attribution, math-AST integrity, display token cleanliness, dataset-domain compatibility, and `replication_package/` completeness), routing findings to their responsible upstream stage.
- **65-Work Canonical Seminal Citation KB & Synchronized Two-Tier Bibliography (`src/research/canonical_bibliography.py`, `data_registry/canonical_method_citations.yaml`).** Pairs live multi-source contemporary retrieval with a pure-ASCII curated knowledge base of foundational psychometric, econometric, survey, multilevel, and simulation-methodology citations (`1923`--`2024`), eliminating recency-truncation and seminal-citation omissions while maintaining 100% synchronization between `references.bib` and `literature_context.json`.
- **Crossed Factorial Protocol Builder, Tier-1 Clinical/Survey Dataset Contracts, and Math-AST Shield (`src/research/phase2_orchestrator.py`, `data_registry/datasets/`).** Expands methodology protocols into full orthogonal factorial grids with confirmatory `R >= 1,900` gates, adds clinical/epidemiological (`nhanes_clinical_survey`, `pbc_colon_clinical_survival`, `actg175_hiv_rct`) and cross-national dataset contracts with venue-domain compatibility guards, and protects inline/display LaTeX math ASTs during post-draft surgical rewrites.

---

## What changed in Version 9 (QMARS v9.0.0)

See [`V9_REPORT.md`](V9_REPORT.md) for the complete V8 evaluation, M0-M6 architecture and defect-closure details, token-meter pricing audit, live Claude Sonnet 5.5 + Haiku 5.5 dual-track certification scorecard, and cryptographic `verify-pipeline` results.

- **Unified Kernel, Interactive Default Workflow, and Standard Social-Science Framing (`qmars/kernel/`, `qmars/cli.py`).** Consolidates DAG execution (`ResearchDAG` with input-hash `--resume` and automatic downstream cascade invalidation), multi-provider routing (`UnifiedLLMRouter` with verified Claude 5.5 cache-write/cache-read/long-context and DeepSeek V4 Flash UTC peak/off-peak metering), sandbox execution (`UnifiedSandboxRunner`), and skill composition (`87` acyclic `SKILL.md` units). `discover -> confirm -> run` is the interactive default (`--hands-off` opt-in), and standard non-ADEMP social-science framing is default (`--preregister` and `--ademp` opt-in) while background SHA-256 protocol locks remain always active.
- **End-to-End W3C PROV-O + RO-Crate 1.1 Cryptographic Lineage (`qmars/provenance_dag.py`, `python -m qmars verify-pipeline`).** Every empirical and methodological study emits `env_lock.json`, an append-only hash-chained `pipeline_trace.jsonl`, a `\val{}` macro-to-artifact-to-script lineage map (`macro_lineage.json`), W3C PROV-O `provenance_manifest.json`, RO-Crate 1.1 `ro-crate-metadata.json`, and human-readable `PIPELINE_TRACE.md`. `python -m qmars verify-pipeline --run-dir <dir>` audits every SHA-256 digest and `\val{}` chain offline at `$0` API spend, failing closed (`exit 1`) on any post-seal tampering.
- **First-Class Empirical Discovery, Domain-General Venues, 7-D Empirical Gate, and Causal Suites (`qmars/empirical_design.py`, `src/empirical_causal_designs.py`, `src/research/empirical_review_gate.py`).** Adds zero-peeking schema-only empirical gap discovery (`qmars discover --track empirical`), SHA-256 `frozen_empirical_design.json` + automated exploratory deviation reconciliation, 4 domain-general empirical venue profiles (`JASA_APPLICATIONS`, `PSYCHOLOGICAL_SCIENCE`, `AJE_EPIDEMIOLOGY`, `SMR_SOCIOLOGY`), a calibrated 7-D Empirical Review Gate, and certified Callaway-Sant'Anna Staggered DiD (`staggered_did_att_gt`), Sharp/Fuzzy Imbens-Kalyanaraman RD (`rd_local_linear_battery`), and cluster-robust IV/2SLS + weak-IV Anderson-Rubin (`iv_2sls_battery`) batteries.
- **Six Methodological Study Archetypes and Canonical Reference Adapters (`src/research/archetypes.py`, `src/research/reference_packages.py`).** Activates tailored contracts, quantitative diagnostics (`evaluate_root_n_consistency`, `compute_pareto_frontier`, `compute_breakdown_crossover`, `verify_tutorial_code_listing`), archetype Claim Cards, full-grid `tables/sim_tab_a1_full_grid.tex`, and adaptive `figures/sim_fig3_archetype.pdf` across all 6 `GAP_TYPES`, paired with canonical `statsmodels` CRVE/MixedLM/GEE and Barnard-Rubin MI adapters and a paired `2 x MCSE` + `>6x` cross-arm SE explosion guard.
- **Scientific Knowledge Graph v3 and Bidirectional Empirical <-> Methodological Loop (`src/findings_memory.py`, `qmars/research_loop.py`, `qmars/estimators/registry.py`).** Upgrades `FindingsMemory` (`v9-findings-memory/3`) with 4 typed relational edge classes (`IDENTIFIES_METHODOLOGICAL_THREAT`, `CALIBRATED_FROM_DATASET`, `BENCHMARKS_ESTIMATOR`, `SUPERSEDES_OR_EXTENDS`), `>= 0.90` baseline coverage-adequacy enforcement on winning arms, `qmars spawn-methods --from-empirical <dir>` to synthesize data-calibrated Monte Carlo DGPs from real empirical threats, and `CertifiedEstimatorRegistry` to transfer SHA-256-pinned certified estimators back into empirical studies.

---

## What changed in Version 8 (QMARS)

See [`V8_REPORT.md`](V8_REPORT.md) for the complete M0-M5 architecture summary, `claude-sonnet-5-5` 8-anchor rubric calibration table, M5 6-domain benchmark provenance and per-dimension medians, and cost breakdown.

- **Unified `qmars` CLI, transparent environment fallback, and dual routing profiles (`qmars/`, `scripts/qmars.py`, `runs/v8_qmars_*.yaml`).** Methodological research is the default entry point (`python -m qmars discover | confirm | run | status` with a mandatory human confirmation gate before paid execution), while V7's empirical pipeline (`python -m qmars empirical ...`) and unseen-dataset onboarding (`python -m qmars onboard ...`) remain first-class subcommands. `qmars/env.py` resolves `QMARS_FINDINGS_MEMORY`, `QMARS_CACHE_DIR`, `QMARS_DATASET_MEMORY`, and `QMARS_REVIEWER_HOME` with automatic fallback to `EDM_ARS_*` and `LSAR_HOME`. Routine stages route through `deepseek-flash` + `claude-haiku-5-5` (`runs/v8_qmars_deepseek_haiku.yaml`, `~$1.51/study` including final Sonnet certification on `B1`) or an Anthropic-only continuity profile (`runs/v8_qmars_claude_sonnet.yaml`).
- **Seven quantitative-methods venue profiles and 81 `SKILL.md` knowledge units (`data_registry/venues/`, `skills/methodology/`).** Adds pure-ASCII venue contracts for `PSYCHOLOGICAL_METHODS`, `PSYCHOMETRIKA`, `JEBS`, `MBR`, `BRM`, `BIOMETRICAL_JOURNAL`, and `STATISTICS_IN_MEDICINE`, alongside dedicated methodology skills enforcing Morris et al. (2019) ADEMP simulation sizing, Boulesteix neutral benchmarking, and `2 x MCSE` statistical-tie discipline.
- **Certified simulation runtime, `R = 25` Anti-Strawman Sanity Oracle, and automated real-data empirical illustrations (`src/research/sim_primitives.py`, `reference_packages.py`, `sanity_oracle.py`, `empirical_illustration.py`).** Provides audited Monte Carlo/MCSE/CRVE/jackknife/conformal primitives, blocks strawman competitors or broken baseline SE formulas during a fast `R = 25` pre-flight check before `R = 1,900` full execution on local CPU (`$0` API spend), and pairs every simulation study with a real-data empirical illustration without observational ground-truth overclaiming.
- **Methodology Epistemic Compiler, Display-First vision audit, and Step `(d3)` surgical PDF repair (`src/research/methodology_claims.py`, `methodology_display_first.py`).** Compiles 5 mandatory `CLM_METH_*` Claim Cards (`ESTIMAND_AND_DGP`, `COMPETING_ARMS_PARITY`, `WINNING_AND_LOSING_REGIMES`, `MCSE_AND_TIES`, `EMPIRICAL_ILLUSTRATION_BOUNDARY`), audits rendered tables/figures before prose drafting, repairs post-compile PDF contradictions under `rewrite_contract` token/number/citation locks, and emits fail-closed `run_status.json` decisions (`src/release.py`).
- **Calibrated 7-D Methods Paper Review Gate, Scientific KG v2 methodological memory, and 6-domain certification (`src/research/methods_review_gate.py`, `src/findings_memory.py`, `scripts/v8_qmars_benchmark_runner.py`).** Calibrated on 8 positive/negative anchors (`4/4` positive anchors `7.086-7.686` vs. `4/4` flawed negative anchors `4.286-5.071`), certified end-to-end across 6 quantitative-methods subfields (`B1..B6`: `6/6` released, `6/6` extracted-text `0E CLEAN`, `5/6` `claude-sonnet-5-5` native-PDF `0E CLEAN`, `6/6` 7-D Methods Gate PASS with median `6.400`), and proven on non-education domain transfer (`ESS_Round_6_2012` in *Statistics in Medicine* and `Leiden_COVID19_EMA` in *Multivariate Behavioral Research*), admitting `5/6` verified studies into fail-closed Scientific KG v2.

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

**Skills.** Methodology rules, dataset conventions, task workflows, figure audits, and writing rules live in 81 `SKILL.md` files under `skills/`. `SkillRegistry` matches applicable skills by stage, task type, and dataset, and injects them through `{{SKILLS}}` placeholders.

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
pip install -e .                   # optional: installs the `qmars` CLI command
```

Python 3.11 or newer is required.

**LaTeX** is required to compile manuscripts (TeX Live or MiKTeX, with `pdflatex` and `bibtex`/`biber` on `PATH`).

**R** is required for the `psychometrics` task type and for CRAN reference-package Monte Carlo batches (`r_helpers/cran_batch_estimators.R`). Install R 4.4+ and:

```r
install.packages(c("lavaan", "mirt", "psych", "semTools", "difR", "CDM", "lme4", "clubSandwich", "survey", "mice", "metafor", "metadat", "netmeta", "weightr"))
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

To onboard a new dataset without writing a registry or specification by hand, point `python -m qmars onboard` (or `python -m src.dataset_stage`) at the raw data file(s) and documentation:

```bash
python -m qmars onboard \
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
export CLAUDE_BACKEND="api"             # "api" (paid Anthropic SDK) or "cli" (subscription Claude Code CLI)
export ANTHROPIC_API_KEY="..."          # required only when CLAUDE_BACKEND=api and provider is anthropic
export OPENAI_API_KEY="..."             # when llm_provider: openai
export SEMANTIC_SCHOLAR_API_KEY="..."   # optional; higher rate limit for literature search
```

Configure the active provider and per-agent model IDs in `config.yaml` under `llm_provider` and `<provider>.models`.

### Personal subscription Claude Code CLI backend (`CLAUDE_BACKEND=cli`)

For personal, locally executed research workflows using an active Claude subscription (`claude-sonnet-5-5` and `claude-haiku-5-5`), you can route Anthropic calls through the official non-interactive Claude Code CLI (`claude -p`) instead of the paid Messages API:

```bash
# 1. Install official Claude Code CLI (v2.1.284+) and sign in with your Claude subscription
curl -fsSL https://claude.ai/install.sh | bash
claude auth login
claude auth status

# 2. Verify subscription preflight (and optional 2-call live smoke test)
.venv/bin/python scripts/claude_cli_smoke_test.py --preflight-only

# 3. Run with CLAUDE_BACKEND=cli (or --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml)
export CLAUDE_BACKEND=cli
```

When `CLAUDE_BACKEND=cli` is active, conflicting paid-API/cloud environment variables (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`, etc.) are automatically stripped from child `claude` processes without modifying `.env`, automatic fallback to the paid Anthropic API is disabled (`CLAUDE_ALLOW_PAID_FALLBACK=false`), and `run_cost.json` records `cost_usd: 0.0` separately from `estimated_api_equivalent_cost_usd`. See [`docs/CLAUDE_CLI_BACKEND.md`](docs/CLAUDE_CLI_BACKEND.md) for complete setup, usage monitoring (`https://claude.ai/settings/usage`), caching, and CLI-vs-API limitations.

---

## Running the pipeline

### Primary methodological track (`python -m qmars` or `qmars`)

```bash
# 1. Discover open methodological gaps across live literature APIs & Scientific KG v3
#    (prompts citing "Author et al. (YYYY)" automatically trigger targeted anchor lookup;
#     --venue accepts canonical IDs like JEBS/BRM or full journal names, or omit for auto)
CLAUDE_BACKEND=cli CLAUDE_CLI_MAX_CONCURRENCY=1 CLAUDE_ALLOW_PAID_FALLBACK=false \
  python -m qmars discover \
  --prompt "Neutral comparison of split, Mondrian, and hierarchical conformal prediction under cluster imbalance" \
  --domain psychology \
  --venue BRM \
  --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml \
  --work-dir output/my_methods_study

# 2. Human confirmation gate (required before simulation or manuscript execution unless --hands-off)
python -m qmars confirm \
  --work-dir output/my_methods_study \
  --select 1 \
  --note "Approved estimand, neutral competitors, and crossed factorial cells"

# 3. Freeze SHA-256 protocol, pass pre-freeze micro-benchmark & R=25 Sanity Oracle,
#    run R=1,900 MC + empirical illustration, draft 6-section manuscript & audit PDF
CLAUDE_BACKEND=cli CLAUDE_CLI_MAX_CONCURRENCY=1 CLAUDE_ALLOW_PAID_FALLBACK=false \
  python -m qmars run \
  --work-dir output/my_methods_study \
  --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml \
  --certify-sonnet

# 4. Run V11 SymPy proof check, strict venue-corpus parity, 3-referee R&R revision, and W3C PROV verification
CAND_DIR=output/my_methods_study/candidates/candidate_01_*
python -m qmars verify-theory --run-dir $CAND_DIR
python -m qmars compare-venues --run-dir $CAND_DIR --strict
CLAUDE_BACKEND=cli CLAUDE_CLI_MAX_CONCURRENCY=1 CLAUDE_ALLOW_PAID_FALLBACK=false \
  python -m qmars revise-rr --run-dir $CAND_DIR --live-llm --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml
python -m qmars verify-pipeline --run-dir $CAND_DIR

# 5. Zero-shot onboard a new journal VenueProfile from a folder of published PDFs ($0)
python -m qmars ingest-venue --pdf-dir path/to/journal_pdfs --venue-id JREE --full-name "Journal of Research on Educational Effectiveness" --register

# 6. Inspect session status, protocol SHA-256, falsifier audits, 7-D Methods Gate, and ledger
python -m qmars status --work-dir output/my_methods_study
```

For paid API execution (`CLAUDE_BACKEND=api`), pass `--profile runs/v8_qmars_deepseek_haiku.yaml` (DeepSeek Flash + Claude Haiku/Sonnet 5.5) or `--profile runs/v8_qmars_claude_sonnet.yaml` (100% Anthropic Claude 5.5 Messages API).

### Empirical secondary-data track (`python -m qmars empirical` / `python -m src.main`)

```bash
# Validate empirical configuration and exit before any API call
python -m qmars empirical --dataset hsls09_public --dry-run

# Run an empirical prediction study on HSLS:09
python -m qmars empirical --dataset hsls09_public \
  --prompt "Predict postsecondary enrolment from ninth-grade mathematics attitudes"

# Run a locked specification (legacy python -m src.main remains 100% compatible)
python -m src.main --research-spec runs/fixtures/spec_x1mtheff_x4college.json \
  --output-dir output/my_causal_run

# Run a specification generated by qmars onboard / src.dataset_stage
python -m qmars empirical \
  --research-spec output/my_onboarded_stage/research_spec.json \
  --output-dir output/my_onboarded_paper

# Resume an interrupted empirical run from its last checkpoint
python -m qmars empirical --dataset hsls09_public \
  --output-dir output/my_run --resume
```

When `--research-spec` is supplied, the specification's `dataset` field determines the data source; passing a conflicting `--dataset` flag is refused before execution. Resumed runs also verify that the requested dataset matches `checkpoint.json`.

Set the default study family in `config.yaml` (`pipeline.task_type`): `prediction`, `causal_soo`, `causal_itr`, `causal_did`, or `psychometrics`.

Each completed run writes `paper.tex`, `references.bib`, `numbers.tex`, `paper.pdf`, intermediate artifacts (`research_spec.json`, `data_report.json`, `results.json`, `fact_sheet.json`, `review_report.json`, `finalize.json`, `run_status.json`), `pipeline.log`, `checkpoint.json`, token ledgers (`token_usage.jsonl`, `run_cost.json`), and a one-page plain-language summary in `run_outcome.md`.

---

## The review gate (optional)

QMARS includes internal track-specific 7-D review gates (`src/research/methods_review_gate.py`, `src/research/empirical_review_gate.py`, and `src/research/meta_review_gate.py`) for iterative in-pipeline scoring.

For independent, anti-Goodharted external publication gating across all **3 tracks** (`empirical`, `methodology`, and `meta_analysis`) and **20 target journals**, QMARS delegates via a sealed black-box subprocess (`src/review_gate.py`, `python -m qmars qmar-gate`) to **QMAR `v2.0.0`** (*Quantitative Methods Auto-Reviewer*, upgraded from LSAR), which runs a `$0.00` deterministic statistical/citation/artifact forensic pre-gate, blind format de-fingerprinting, sequential multi-persona referee panels, non-compensatory editorial vetoes, and two-sided Many-Facet Rasch (`MFRM`) credible-bound cutoffs:

```bash
export QMAR_HOME=/path/to/QMAR   # falls back automatically to QMARS_REVIEWER_HOME / QMARS_LSAR_HOME / LSAR_HOME
python -m qmars qmar-gate --run-dir output/my_study/candidates/candidate_01 --venue RESEARCH_SYNTHESIS_METHODS --track methodology
```

Set `review_gate.enabled: true` in `config.yaml` to activate the external QMAR/LSAR gate automatically during runs, or invoke `python -m qmars qmar-gate` on any compiled candidate bundle.

---

## Cost

`config.yaml` and `runs/v8_qmars_*.yaml` record token prices and fail-closed per-run USD spending caps. All Monte Carlo simulations (`R = 1,900` replications/cell) and real-data empirical illustrations execute on local CPU (`$0` API spend).

Across measured V8 and V7 evaluation batches (`deepseek-flash`: `0.15 / 0.015 / 0.60` USD per million uncached-input / cached-input / output tokens; `claude-haiku-5-5`: `0.10 / 0.01 / 0.50`; `claude-sonnet-5-5`: `2.00 / 0.10 / 10.00`):

| Profile / Quantity | Measured mean (range) |
|---|---|
| **V8 QMARS Hybrid Methodological Study + Sonnet Certification** (`runs/v8_qmars_deepseek_haiku.yaml`, `B1`) | **`$1.51 / study`** (incl. `R = 1,900` sim, real-data illustration, 2 post-hoc falsifiers & 3-review Sonnet 7-D Gate) |
| **V8 QMARS Anthropic Claude 5.5 Continuity Profile** (`runs/v8_qmars_claude_sonnet.yaml`, `B2..B6` incl. iterative hardening) | **`~$3.02 mean / study`** (`$2.45-$4.22`, `$0` DeepSeek required; `$18.14` total across all 6 M5 cells) |
| **V8 M4 8-Anchor 7-D Methods Rubric Calibration** (`claude-sonnet-5-5`, 24 blind reviews) | **`$1.84 total`** (`4/4` positive passed, `4/4` negative rejected) |
| V7 All-`deepseek-flash` empirical pipeline + 2-pass Step `d3` (`runs/v7_deepseek_default.yaml`) | **~$0.19 / paper** (`$0.16-$0.23`, `6/6` released) |
| V7 Claude M2 (`claude-sonnet-5-5` + `claude-haiku-5-5`, 5 cells) | **~$1.20 / paper** (`$1.02-$1.32`, `4/5` falsifier-clean) |
| V7 Claude M4.5 Full-Stack + Step `d3` (`runs/v7_claude_default.yaml`, 6 cells) | **~$1.70 median / paper** (`$1.46-$1.89` across 5 cells, `6/6` released) |
| Prompt-cache hit share | >70% Writer, ~45-55% Critic |

Every model call writes raw prompt, cached-prompt, and completion token counts with a UTC timestamp to `token_usage.jsonl`. `src/cost.py` computes `run_cost.json` at the rate active at each call's timestamp; an unconfigured model reports `null` and halts `RunGuard` (`src/run_guard.py`) cleanly without recording `$0`. Check `config.yaml` against your provider's current price table before quoting dollar figures.

---

## Quantitative-methods track (primary)

`qmars/` and `src/research/` implement the end-to-end methodological simulation and real-data empirical-illustration pipeline (see [`V8_REPORT.md`](V8_REPORT.md), [`docs/V8_QMARS_PLAN.md`](docs/V8_QMARS_PLAN.md), and [`docs/PHASE2_GAP_DISCOVERY.md`](docs/PHASE2_GAP_DISCOVERY.md)):

- `src/research/live_scan.py`, `scan.py`, and `gap_discovery.py`: query arXiv (`stat.ME`, `stat.ML`, `stat.AP`, `econ.EM`), Crossref/OpenAlex methodology venues (*Psychometrika*, *JEBS*, *Psychological Methods*, *MBR*, *BRM*, *Biometrical Journal*, *Statistics in Medicine*), Semantic Scholar citation graphs, and prior verified nodes in Scientific KG v2 (`FindingsMemory`) to synthesize candidate `GapMemo` records gated by human sign-off (`python -m qmars confirm`).
- `src/research/protocol.py`, `sim_primitives.py`, `reference_packages.py`, and `sanity_oracle.py`: derive ADEMP Monte Carlo replication counts from target MCSE (`R = ceil(p(1 - p) / MCSE^2) = 1,900` for 95% coverage at MCSE `0.005`), freeze canonical `.json` protocols by SHA-256, verify canonical statistical formulas and package parity, and enforce an `R = 25` Anti-Strawman Sanity Oracle before full local-CPU simulation runs.
- `src/research/empirical_illustration.py`, `methodology_claims.py`, `methodology_display_first.py`, and `methods_review_gate.py`: execute real-data empirical illustrations, compile 5 mandatory `CLM_METH_*` Claim Cards, run pre-write Display-First vision audits + post-compile Step `(d3)` surgical PDF repair, verify `0E` post-hoc falsifiers, and gate against the calibrated 7-D Methods Paper Rubric (`>= 6.20` overall, `>= 4.50` per dimension) before atomic admission to Scientific KG v2.
- **Certified methodological studies:** In addition to V7 Phase 2 Studies 1-4 (archived under `runs/phase2_study*`), QMARS `v8.0.0` certified 6 automated studies end-to-end across 6 subfields and 6 methods journals (`scripts/v8_qmars_benchmark_runner.py`: `B1` *Psychometrika* / `TIMSS_2023`, `B2` *JEBS* / `Project_STAR`, `B3` *Psychological Methods* / `hsls09_public`, `B4` *BRM* / `els_2002`, `B5` *Statistics in Medicine* / `ESS_Round_6_2012`, and `B6` *MBR* / `Leiden_COVID19_EMA` — `6/6` released, `6/6` 7-D Methods Gate PASS, `6/6` extracted-text `0E CLEAN`, `5/6` Sonnet native-PDF `0E CLEAN`).

---

## Repository layout

```
pyproject.toml              package metadata (`qmars` v11.0.0 CLI entrypoint), dependencies, pytest & ruff config
qmars/                      unified QMARS v11.0.0 CLI (discover, confirm, run, run-loop, compare-venues, verify-theory, revise-rr, ingest-venue, verify-pipeline, status, spawn-methods, empirical, onboard), Unified Kernel (qmars/kernel/), 3-referee R&R engine (rr_loop.py), venue parity loop (venue_loop.py), PDF venue ingester (venue_ingest.py), provenance DAG, empirical design & estimator registry
src/                        pipeline and verification source
  agents/                   ProblemFormulator, RedTeamer, DataEngineer, Analyst, Investigator, ParallelCritic, OutlineAgent, Writer, MicroFalsifier, Verifier
  skills/                   runtime SKILL.md matching and prompt composition
  figures/                  display checks and release-fact producers
  ideation/                 advisory idea screening and tournament ranking
  research/                 QMARS live gap discovery & author-year anchor lookup, venue parity comparator, two-tier canonical bibliography, protocol AST fidelity, faceted lattice displays & PyMuPDF visual gate, SymPy symbolic proof verifier, sim_primitives, Sanity Oracle, empirical_illustration, Claim Cards, 7-D Methods & Empirical Review Gates
  claude_cli_backend.py     subscription Claude Code CLI (`claude -p`) transport with env isolation & billing safeguards
  orchestrator.py           twelve-state empirical pipeline state machine
  analysis_engine.py        deterministic causal and psychometric execution engine
  analysis_helpers.py       certified statistical estimators and bootstrap helpers
  empirical_causal_designs.py  staggered DiD, Sharp/Fuzzy RD, IV/2SLS + Anderson-Rubin, Table 3 heterogeneity/placebo & HSLS:09 pseudo-school clustering
  certified_probes.py       bounded adaptive robustness probes for Investigator
  claim_ledger.py           deterministic per-section Claim Cards (Epistemic Compiler)
  display_subgraph.py       Display-First table/figure preview compile & vision audit
  pdf_falsifier_repair.py   Step (d3) post-compile PDF falsifier + locked surgical repair
  dataset_memory.py         cross-run dataset profile cache
  findings_memory.py        fail-closed atomic Scientific Knowledge Graph v3 (empirical + methodological nodes & typed edges)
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
skills/                     94 SKILL.md knowledge units across dataset, methodology, meta-analysis, task-type, figures, writing
data_registry/              curated dataset schemas (incl. 7 CRAN::metadat contracts), venue_norms_v10.yaml, 127-work canonical_method_citations.yaml, and 20 pure-ASCII venue profiles (9 methodology/measurement + 3 research-synthesis + 4 domain-general empirical + 4 education/data-mining)
templates/                  ACM sigconf and APA 7 journal LaTeX templates
r_helpers/                  certified R scripts for 3-engine CRAN meta-analysis (metafor, clubSandwich, lavaan, netmeta, weightr), IRT, CFA, omega, DIF, invariance, CDM, and batch CRAN estimators (lme4, survey, mice)
runs/                       V12/V11 subscription-CLI profiles (v12_qmars_*.yaml, v11_qmars_*.yaml), V10/V9/V8/V7 profiles, benchmark fixtures, Phase 2 frozen protocols
scripts/                    qmars.py entrypoint, Claude CLI smoke test, V8 rubric calibrator & benchmark runner, public-path audit
docs/                       Claude CLI backend guide, V12/V11/V10 reports, V8 master plan, capability summary, venue guidelines
tests/                      offline unit and regression tests across V6--V12 milestones, QMAR v2 subprocess gate, and subscription CLI backend
```

`SPEC.md` defines the inter-agent schemas and architecture contracts. `CLAUDE.md` documents the repository's engineering and coding rules.

---

## Tests

```bash
pytest -q tests/test_v12_meta_analysis_suite.py tests/test_qmar_v2_subprocess_gate.py tests/test_v11_m*.py tests/test_v10_*.py tests/test_v9_*.py tests/test_v8_*.py tests/test_v7_*.py tests/test_claude_cli_backend.py
pytest tests/ -q                                 # full suite
pytest tests/ -q -m "not slow"                   # skip slow R and Monte Carlo certification gates
pytest tests/ -q -k "not integration"            # skip integration tests requiring local raw CSVs
python -m src.host_selftest                      # 10-check deterministic host self-test (<10s)
python scripts/audit_public_paths.py             # verify zero local paths, emails, or credentials
ruff check qmars/ src/ tests/                    # lint
```

Provider clients are faked in `tests/conftest.py`, and `QMARS_FINDINGS_MEMORY` / `QMARS_CACHE_DIR` (with transparent fallback to `EDM_ARS_FINDINGS_MEMORY` / `EDM_ARS_CACHE_DIR`) isolate test runs from `findings_memory/` and `.cache/`. Note that `tests/test_end_to_end.py` and `tests/test_orchestrator.py` exercise full HSLS:09 runs and require `data/raw/hsls_17_student_pets_sr_v1_0.csv` on disk.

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
  author={Pan, Chenguang and Zhang, Zhou and Xiao, Weixuan and Yao, Chengyuan}, % audit-allow-path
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
