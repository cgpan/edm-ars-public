# QMARS Version 8 (`v8.0.0`) Master Architecture & Implementation Plan (M0–M5)

- **System Name:** **QMARS — Quantitative Methods Automated Research System** *(evolving from EDM-ARS `v7.0.0`)*
- **Drafted:** 2026-12-16
- **Target Branch:** `v8/architecture` *(branched off `main` @ `d39a5b9`, tag `v7.0.0`)*
- **Status:** Owner architectural decisions locked; ready for Milestone M0 execution in a fresh session.

---

## 1. Executive Charter & Locked Owner Decisions

QMARS Version 8 transforms the system from an educational empirical-paper pipeline (`EDM-ARS v7.0.0`) into a **domain-general quantitative methodology research system (`QMARS v8.0.0`)** capable of detecting unresolved methodological gaps from a researcher's prompt, gating on explicit human confirmation, freezing preregistered ADEMP protocols by SHA-256, executing verified Monte Carlo simulations paired with real-data empirical illustrations, and compiling falsifier-clean manuscripts for top quantitative-methods journals.

### 1.1 Locked Architectural Decisions (2026-12-16)

1. **Dual-Track Mix Mode (Methodology Default + Empirical Subcommand):**
   - **Primary Default Track (`methodology`):** Prompt-driven methodological studies (`python -m qmars discover | confirm | run | status`) covering all six methodological gap families (`neutral_comparison`, `assumption_relaxation`, `setting_transfer`, `new_estimand`, `computational_improvement`, `software_tutorial`).
   - **Supported Subcommand Track (`empirical`):** Full backward-compatible support for V7's certified 12-state empirical study engine (`prediction`, `causal_soo`, `causal_itr`, `causal_did`, `psychometrics`) via `python -m qmars empirical ...`, plus automated unseen-dataset onboarding via `python -m qmars onboard ...`.
2. **CLI, Python Package & Environment Identity (`qmars` + `EDM_ARS_*` Fallback):**
   - Primary CLI/Python entrypoint: `python -m qmars` (top-level package `qmars/` and thin wrapper `scripts/qmars.py`).
   - Environment variables: `QMARS_*` (`QMARS_CACHE_DIR`, `QMARS_FINDINGS_MEMORY`, `QMARS_CONFIG`, `QMARS_LSAR_HOME`) checked first, with transparent automatic fallback to legacy `EDM_ARS_*` / `LSAR_HOME` variables so zero existing tests, scripts, or CI workflows break.
   - **Git repository directory and remote name remain unchanged** (`edm-ars-public`) during M0–M5 development; historical V6/V7 benchmarks and the `pan2026edmars` technical report citation remain preserved.
3. **Provider Routing & Budget Discipline (\$100 Total Claude Budget; ~\$68.50 Remaining):**
   - **Routine LLM Routing (`runs/v8_qmars_deepseek_haiku.yaml`):** Route high-token generation, query planning, gap synthesis, ADEMP drafting, simulation/empirical codegen, parallel manuscript writing, multimodal display vision audits, and Step `(d3)` PDF repair loops through **`deepseek-flash`** (NEVER `deepseek-v4-pro`). Route cross-family adversarial critiques (gap ranking, Stage 1 ADEMP Red-Teamer, in-loop section Micro-Falsifier) through **`claude-haiku-5-5`**.
   - **Compute Routing:** Execute all Monte Carlo simulations and empirical dataset analyses on **local CPU (`$0` API spend)**.
   - **Frontier Reservation:** Reserve **`claude-sonnet-5-5`** strictly for M4 Methods-Paper Rubric anchor calibration and M5 final `v8.0.0` cross-family native-PDF certification (`--certify-sonnet`).
   - **Hard Run Caps:** Enforce fail-closed per-run USD caps via `Phase2BudgetTracker` (`total_run_cap: $5.00`, `anthropic_run_cap: $2.50`, `deepseek_run_cap: $2.50`, auto-flushed to `budget_ledger.json` after every LLM call).

### 1.2 Non-Negotiable Hygiene, Branch & Sealed-File Rules

- **NEVER read or modify sealed/frozen files:**
  - `runs/heldout/`
  - `src/prose_style.py`
  - `src/prose_heldout_sealed.py`
  - `src/style_pass.py`
  - `src/prose_checks.py`
  - `LSAR-public/config.yaml`
- **NEVER modify frozen historical branches or tags:**
  - Leave `main` (until `v8.0.0` owner release sign-off), `v7/architecture`, `phase1j-eval`, `improve/phase1*`, `v7/phase2-study2`, `v7/phase2-study3`, and `v7/phase2-study4` untouched.
  - Do **not** `git push` any branch unless explicitly requested by the owner.
- **Public-Path Hygiene:**
  - Zero machine-local absolute paths, personal usernames, emails, or API keys in any tracked file. Run `.venv/bin/python scripts/audit_public_paths.py` before every milestone commit (`0` new findings required).

---

## 2. Verified Starting State & Asset Inventory

### 2.1 Git Branches & Completed Phase 2 Assets Ready for Consolidation

| Branch | Head Commit | Contents & Verification Status |
| :--- | :---: | :--- |
| `main` (tag `v7.0.0`) | `d39a5b9` | Full V7 empirical architecture (M1–M4.5 + Step `d3`), 154 V7 tests, plus **Phase 2 Study 1** (`runs/phase2_study1_multilevel_fair_cate/`, `src/research/sim_multilevel_fair_cate.py`, `src/research/v7_bridge.py`; double cross-family `CLEAN` + LSAR `6.000`). |
| `v7/phase2-study2` | `2d38e92` | **Phase 2 Study 2** (*Plausible Values × Local-SAM Neutral Comparison* + TIMSS 2023): 10 purely additive files (`runs/phase2_study2_plausible_values_sam/`, `src/research/sim_plausible_values_sam.py`, `scripts/v7_phase2_{freeze,run}_study2.py`, `tests/test_v7_phase2_study2.py`; `0E/0W` `CLEAN`). |
| `v7/phase2-study3` | `9723cf6` | **Phase 2 Study 3** (*Hierarchical Group-Conditional Conformal Prediction Under ICS & Segregation* + ELS:2002): 10 purely additive files (`runs/phase2_study3_hierarchical_conformal/`, `src/research/sim_hierarchical_conformal.py`, `scripts/v7_phase2_{freeze,run}_study3.py`, `tests/test_v7_phase2_study3.py`; `0E/0W` `CLEAN`). |
| `v7/phase2-study4` | `ce3a183` | **Phase 2 Study 4** (*Algorithmic Fairness Auditing Under Informative Longitudinal Attrition MAR vs. MNAR* + HSLS:09 200-BRR): 10 purely additive files (`runs/phase2_study4_fairness_attrition/`, `src/research/sim_fairness_attrition.py`, `scripts/v7_phase2_{freeze,run}_study4.py`, `tests/test_v7_phase2_study4.py`; `0E/0W` `CLEAN`). |
| `v7/phase2-auto-pipeline` | `9f2be62` (+ docs) | **Automated Prompt-Driven Phase 2 Pipeline**: 7 additive files (`runs/v7_phase2_deepseek_haiku.yaml`, `src/research/{llm_router,live_scan,auto_gap_discovery,phase2_orchestrator}.py`, `scripts/v7_phase2_orchestrate.py`, `tests/test_v7_phase2_auto_pipeline.py`; `159/159` V7 tests passing + live end-to-end smoke verified). |

> **Critical Git History Note for M0:** `main` (`d39a5b9`) was created as a clean release sync from `v7/architecture`, whereas `v7/phase2-study2..4` were branched earlier off `82423e6`. All three study commits (`2d38e92`, `9723cf6`, `ce3a183`) are single-commit, 100% additive changes with zero overlapping paths. In M0, **cherry-pick** those three commits onto `v8/architecture` (do **not** `git merge v7/phase2-study2..4`), then merge `v7/phase2-auto-pipeline` (which was branched directly off `d39a5b9`).

### 2.2 Local Datasets Already Available for Cross-Domain Methodological Illustrations

`src/research/live_scan.py::discover_local_datasets()` already catalogs 13 real datasets across `data_registry/datasets/` and `data/raw/` (excluding sealed directories), spanning **both educational and broader social/behavioral/psychological sciences**:
- **General Social & Psychological Panels (Non-Education Domain Transfer):** `ESS_Round_6_2012` (European Social Survey multi-country complex survey), `Leiden_COVID19_EMA` (intensive longitudinal ecological momentary assessment panel).
- **Randomized Experiments & Longitudinal Surveys:** `Project_STAR` (multi-site clustered RCT), `hsls09_public` (longitudinal with 200 BRR weights), `els_2002` (school-clustered longitudinal panel), `ECLS_K_1998_99` (multi-wave growth panel), `did_els_hsls_panel` (repeated cross-cohort panel).
- **International Psychometric & Plausible-Value Assessments:** `TIMSS_2023`, `PISA_2022`, `ICCS_2016`, plus fine-grained item-response / log data (`assistments_0910`).

### 2.3 Concrete Gaps Identified Between Current `phase2_orchestrator.py` and Target `QMARS v8.0.0`

Our live smoke verification of `v7/phase2-auto-pipeline` (`$0.0555` end-to-end compile + `$0.0187` post-hoc audit) surfaced six specific architectural gaps that M1–M4 will close:
1. **Pipeline Split (Missing Display-First & Step `d3` Repair):** `phase2_orchestrator.py` currently builds standalone LaTeX and runs `v7_falsifier_check.py` post-hoc *without* V7's pre-write `Display-First` preview/vision audit (`src/display_subgraph.py`), iterative Step `(d3)` macro-shadow surgical PDF repair (`src/pdf_falsifier_repair.py`), sentence-level citation fidelity (`src/citation_fidelity.py`), or `src/release.py` fail-closed gating.
2. **Education-Only Venues & Branding:** `data_registry/venues/` only contains `aera_open.yaml`, `edm.yaml`, `jedm.yaml`, and `jla.yaml` — zero quantitative-methods journals (*Psychological Methods*, *Psychometrika*, *JEBS*, *MBR*, *BRM*, *Biometrical Journal*, *Statistics in Medicine*).
3. **Simulation-Only Codegen & Homebrew Strawman Risk:** Autonomously generated `generated_sim.py` currently writes all competing estimators from scratch in NumPy and skips executing the real-data empirical illustration. Top methodology venues require canonical CRAN/Python reference packages (where applicable), pre-run validity-zone sanity checks, and a coupled real-data illustration (**Table 2 / Figure 2**).
4. **Missing Methodology-Specific Claim Cards:** Live post-hoc falsification caught three preventable prose-vs-record mismatches: (a) omitting the frozen replication target when disclosing a dry-run deviation, (b) claiming an Oracle arm was excluded from coverage while plotting it in Table 1/Figure 1, and (c) mentioning a secondary metric (Spearman rank correlation) described in the protocol text when `simulation_cells` only recorded standard bias/RMSE/SE/coverage fields. Deterministic `MethodologyClaimCards` in M3 will make all three impossible.
5. **Uncalibrated Methods-Paper Review Gate:** `docs/PHASE2_GAP_DISCOVERY.md` (§6) explicitly notes that LSAR's empirical rubric is not calibrated for methodological papers (which require scoring estimand identification, ADEMP rigor, Boulesteix neutrality, algorithmic correctness, empirical illustration honesty, and practitioner guidance).

---

## 3. Target QMARS V8 Architecture

```
                         python -m qmars <subcommand>
                                      |
        +-----------------------------+-----------------------------+
        | (default: methodology track)                              | (subcommand: empirical / onboard)
        v                                                           v
  [Phase A: Automated Gap Discovery]                       qmars empirical -> src/main.py (V7 12-state engine)
  1. Researcher Prompt -> query_planner (deepseek-flash)   qmars onboard   -> src/dataset_stage.py
  2. Multi-Source Live Scan (S2 + arXiv + Crossref + OpenAlex)
     + Scientific KG v2 Deduplication + Local Dataset Catalog
  3. Citation-Grounded GapMemo Synthesis (deepseek-flash)
  4. Cross-Family Editorial Critique & Ranking (claude-haiku-5-5)
        |
        v  (writes gap_candidates.md; ALL sign_off = "pending")
  ==================== MANDATORY HUMAN CONFIRMATION GATE ====================
  `python -m qmars confirm --work-dir <dir> --select <id> --note "..."`
  (Fail-closed `HumanSignOffRequiredError` blocks ALL downstream stages until signed)
  ===========================================================================
        |
        v
  [Phase B: Gated Methodological Execution & Verification State Machine]
  S1 FREEZING          ADEMP Drafter (deepseek-flash) + Cross-Family Red-Teamer
                       (claude-haiku-5-5) + 1-step pre-freeze patch -> SHA-256 freeze
  S2 SANITY_CHECKING   Compose sim via `sim_primitives` + Python/R `reference_packages`
                       -> AST guard -> R=25 N_small vs N_large Anti-Strawman Sanity Oracle
  S3 SIMULATING        Full local-CPU Monte Carlo execution (R = ceil(p(1-p)/MCSE^2), $0 API)
  S4 ILLUSTRATING      Sandboxed real-data empirical illustration on matched local dataset
                       (`DatasetMemory` / `dataset_stage`) -> `results["empirical_illustration"]`
  S5 DISPLAY_FIRST     Code-built Table 1 (Sim), Table 2 (Empirical), Fig 1, Fig 2
                       -> standalone pdflatex preview + multimodal vision audit (deepseek-flash)
  S6 CLAIM_COMPILING   `MethodologyClaimCards` (2xMCSE pairwise dominance/tie matrix,
                       non-win boundary, protocol/deviation locks, metric-inventory locks)
  S7 WRITING           Venue-structured (`PSYCHOLOGICAL_METHODS`, `PSYCHOMETRIKA`, `JEBS`, ...)
                       parallel locked-\val{} drafting (deepseek-flash) + Cross-Family
                       Micro-Falsifier (claude-haiku-5-5) + Cross-Section Sync
  S8 VERIFYING & d3    Compile PDF -> Step (d3) macro-shadow PDF Falsifier Repair Loop
                       (deepseek-flash, <=3 passes with rollback) + citation_fidelity
                       + fail-closed release battery (`release.py`)
  S9 REVIEW & KG       Calibrated 7-D Methods Review Gate + optional `--certify-sonnet`
                       native-PDF audit -> atomic admission into Scientific KG v2
```

---

## 4. Milestone-by-Milestone Implementation Plan (M0–M5)

Each milestone concludes with offline unit/integration tests, `.venv/bin/python scripts/audit_public_paths.py` (`0` new findings), full V7+V8 regression pass, and a clean atomic commit on `v8/architecture`.

---

### Milestone M0 — Branch Setup & Phase 2 Asset Consolidation

**Objective:** Establish `v8/architecture` off `v7.0.0` (`main` @ `d39a5b9`) and consolidate Studies 1–4 plus the prompt-driven auto-pipeline into a single conflict-free baseline.

#### Exact Execution Steps
1. Verify clean working tree and create `v8/architecture`:
   ```bash
   git checkout main
   git status -sb   # must be clean at d39a5b9 (tag v7.0.0)
   git checkout -b v8/architecture
   ```
2. Cherry-pick the three additive study commits (`30` new files, `0` conflicts):
   ```bash
   git cherry-pick 2d38e92 9723cf6 ce3a183
   ```
3. Merge `v7/phase2-auto-pipeline` (`7` new code/test files + `docs/V8_QMARS_PLAN.md`, `0` conflicts):
   ```bash
   git merge --no-ff v7/phase2-auto-pipeline -m "v8(m0): consolidate Phase 2 Studies 2-4 and automated gap-discovery pipeline onto v8/architecture"
   ```
4. Verify sealed-file integrity and baseline test suites:
   - Confirm `git diff main..HEAD -- runs/heldout src/prose_style.py src/prose_heldout_sealed.py src/style_pass.py src/prose_checks.py` is completely empty (`0` lines).
   - Run `.venv/bin/python -m src.host_selftest`.
   - Run `.venv/bin/pytest -q tests/test_v7_*.py` (must pass `159+` V7 tests plus `test_v7_phase2_study{2,3,4}.py`).
   - Run `.venv/bin/python scripts/audit_public_paths.py`.

#### M0 Exit Gate
- `v8/architecture` contains Studies 1–4 (`runs/phase2_study1..4_*/`, `src/research/sim_*.py`), the automated pipeline (`src/research/{llm_router,live_scan,auto_gap_discovery,phase2_orchestrator}.py`), and `docs/V8_QMARS_PLAN.md` with `0` test failures and `0` sealed-file diffs.

---

### Milestone M1 — `QMARS` CLI/Namespace, Env Fallback, Domain Generalization & Methods Venues

**Objective:** Introduce the `qmars` CLI & Python entrypoint (methodology primary, `empirical` and `onboard` subcommands), `QMARS_*` → `EDM_ARS_*` environment fallback, domain-general methodological prompts/skills, and 7 verified quantitative-methods journal venue profiles.

#### Files to Create / Modify
1. **New `qmars/` Top-Level Package & Wrapper (`qmars/__init__.py`, `qmars/__main__.py`, `qmars/cli.py`, `qmars/env.py`, `scripts/qmars.py`):**
   - `qmars/__init__.py`: defines `__version__ = "8.0.0-dev"`, `SYSTEM_NAME = "QMARS"`, `SYSTEM_FULL_NAME = "Quantitative Methods Automated Research System"`.
   - `qmars/env.py`: `get_env(qmars_key: str, legacy_key: str | None = None, default: str | None = None) -> str | None` mapping:
     - `QMARS_CACHE_DIR` → `EDM_ARS_CACHE_DIR`
     - `QMARS_FINDINGS_MEMORY` → `EDM_ARS_FINDINGS_MEMORY`
     - `QMARS_CONFIG` → `EDM_ARS_CONFIG`
     - `QMARS_LSAR_HOME` → `LSAR_HOME`
     Also exports `sync_legacy_env()` at CLI startup so when a user sets `QMARS_CACHE_DIR`, internal V7 modules reading `EDM_ARS_CACHE_DIR` automatically see it without invasive edits across 50 legacy files.
   - `qmars/cli.py`: unified `argparse` router:
     - `python -m qmars discover --prompt "..." --work-dir ... [--venue PSYCHOLOGICAL_METHODS] [--domain psychology|education|biostatistics|social_science|general]`
     - `python -m qmars confirm --work-dir ... --select 1 [--note "..."]`
     - `python -m qmars run --work-dir ... [--stages freeze,execute,manuscript,audit] [--venue ...] [--certify-sonnet]`
     - `python -m qmars status --work-dir ...`
     - `python -m qmars empirical [all existing src.main flags...]` → delegates directly to `src.main`!
     - `python -m qmars onboard [all existing src.dataset_stage flags...]` → delegates directly to `src.dataset_stage`!
   - Keep `scripts/v7_phase2_orchestrate.py` and `python -m src.main` working as backward-compatible aliases.
2. **Quantitative-Methods Venue Profiles (`data_registry/venues/*.yaml`):**
   Create 7 verified journal venue profiles compatible with `src/venues.py::parse_profile()`:
   - `data_registry/venues/psychological_methods.yaml` (*Psychological Methods*, APA 7 journal style, ~8,000–10,000 target words, abstract ≤ 250 words, structure: Introduction, Theoretical Framework & Estimands, Preregistered ADEMP Simulation Design, Monte Carlo Simulation Results, Empirical Illustration, Discussion & Practical Recommendations).
   - `data_registry/venues/psychometrika.yaml` (*Psychometrika*, psychometric/latent-variable emphasis, formal identification & asymptotic properties section).
   - `data_registry/venues/jebs.yaml` (*Journal of Educational and Behavioral Statistics*, hierarchical/survey/causal methodology structure).
   - `data_registry/venues/mbr.yaml` (*Multivariate Behavioral Research*).
   - `data_registry/venues/brm.yaml` (*Behavior Research Methods*, computational benchmarks & software availability emphasis).
   - `data_registry/venues/biometrical_journal.yaml` (*Biometrical Journal*, neutral comparison & Pawel et al. 2024 QRP-avoidance checklist).
   - `data_registry/venues/statistics_in_medicine.yaml` (*Statistics in Medicine*, Morris et al. 2019 ADEMP canonical structure).
3. **V8 Routing Profile & Domain-General Prompts/Skills:**
   - Add `runs/v8_qmars_deepseek_haiku.yaml` (making it the default profile in `qmars`, keeping `runs/v7_phase2_deepseek_haiku.yaml` intact).
   - Update `src/research/live_scan.py` Crossref journal ISSN/query filters and `src/research/auto_gap_discovery.py` prompts so domain framing adapts dynamically to `--domain` (defaulting to general quantitative methodology across psychology, biostatistics, education, econometrics, and social science rather than assuming educational data only).
   - Add 3 composable methodological skill files under `skills/methodology/`:
     - `skills/methodology/ademp_preregistration/SKILL.md`
     - `skills/methodology/boulesteix_neutrality/SKILL.md`
     - `skills/methodology/mcse_two_sigma_reporting/SKILL.md`
4. **Tests (`tests/test_v8_m1_qmars_cli_and_venues.py`):**
   - Test all `python -m qmars` subcommands (`--help`, `discover/confirm/run/status` offline mock flow, `empirical --dry-run` delegation, `onboard --help` delegation).
   - Test `QMARS_*` → `EDM_ARS_*` environment synchronization.
   - Test `src.venues.load_venue()` across all 7 new quantitative-methods venue YAMLs (`0` schema errors).

#### M1 Exit Gate
- `python -m qmars` runs both methodological and empirical (`--dry-run`) modes cleanly; all 11 venues (4 legacy + 7 quantitative methods) load via `src/venues.py`; all V7 + M1 tests pass.

---

### Milestone M2 — Certified Methodological Runtime: `sim_primitives`, Reference Packages, Pre-Run Sanity Oracle & Dual Sim + Real-Data Execution

**Objective:** Eliminate brittle from-scratch codegen and homebrew strawman approximations by giving QMARS a tested simulation primitive library, Python/CRAN reference-package adapters, an automated pre-run consistency/sanity oracle, and automated real-data empirical illustration execution.

#### Files to Create / Modify
1. **Deterministic Simulation Primitives (`src/research/sim_primitives.py`):**
   - `compute_cell_metrics_with_mcse(estimates, model_ses, true_estimand, nominal_coverage=0.95) -> SimulationCellResult`: exact Morris et al. (2019) formulas for bias + MCSE, empirical SE + MCSE, jackknife/delta RMSE + MCSE, mean model SE, coverage + binomial MCSE, and convergence rate.
   - `compute_pairwise_contrasts(estimates_by_method, true_estimand) -> dict`: paired replicate-level differences (`\Delta_bias`, `\Delta_mse`, `\Delta_coverage`) with paired MCSEs (`mcse_delta`) and `exceeds_2x_mcse: bool` flags!
   - `calibrate_logistic_intercept(linear_predictor, target_rate, tol=1e-6) -> float`: deterministic monotone bisection solver for prevalence and MAR/MNAR missingness rates.
   - `generate_clustered_panel(...)`, `apply_missingness_mechanism(...)`, `generate_likert_irt_responses(...)`: fast vectorized NumPy DGP building blocks that `generated_sim.py` can import directly.
2. **Canonical Python & CRAN R Reference Package Bridge (`src/research/reference_packages.py`):**
   - Inspects runtime availability of Python packages (`numpy`, `scipy`, `statsmodels`, `sklearn`) and installed R packages via `src/r_bridge.py` (`lavaan`, `mirt`, `psych`, `semTools`, `difR`, `CDM`, `lme4`, `sandwich`, `mice` — auto-detecting what is installed locally without failing if an optional R package is absent).
   - Injects an **Available Verified Reference Implementations** catalog into `protocol_drafter` and `sim_codegen` so protocols only promise CRAN/Python estimators actually executable on the host, and provides clean `run_r_estimator_batch(...)` helpers for R-backed arms.
   - Update `validate_generated_sim_ast()` to permit `from src.research.sim_primitives import ...` and `from src.research.reference_packages import ...` while keeping raw network/`subprocess`/sealed-file imports blocked.
3. **Pre-Run Anti-Strawman Sanity Oracle (`src/research/sanity_oracle.py`):**
   - Runs automatically after the `R = 20` smoke test and **before** the full `R = 1,900` CPU run:
     - Executes `R_sanity = 25` replications on the null / well-specified baseline DGP cell at `N_small` and `2 * N_small`.
     - **Fails & triggers codegen self-heal if:**
       1. Any non-Oracle arm has `empirical_se < 1e-10` (constant bug),
       2. Any arm has `convergence_rate < 0.80` in the null baseline cell,
       3. Any arm's `model_se_mean` differs from `empirical_se` by `> 5x` in the null baseline cell (broken variance formula / wrong degrees-of-freedom scaling), or
       4. Every competing arm yields bit-identical estimates (`max |est_A - est_B| < 1e-12`, copy-paste arm bug).
   - Writes `sanity_oracle_report.json` inside the candidate directory.
4. **Automated Real-Data Empirical Illustration Runner (`src/research/empirical_illustration.py`):**
   - Given the frozen protocol's `recommended_dataset` and `empirical_plan`, inspects the dataset profile via `src/dataset_memory.py` / `data_registry/datasets/` (column names, sample size, missing codes, cluster/weight columns — never raw rows in prompts!).
   - Generates and executes `generated_empirical.py` under the same AST safety guard + subprocess sandbox (`timeout=180s`), applying the competing arms from `generated_sim.py` to the real dataset (either comparing point estimates / SEs / runtime / method divergence on real outcomes, or masked-holdout calibration when specified).
   - Emits `results["empirical_illustration"]` (`dataset_id`, `raw_n`, `analytic_n`, `n_clusters`, `weight_spec`, `causal_or_descriptive_scope`, `arm_estimates`, `pairwise_divergences`, `runtime_sec`), adds all empirical numbers to `numbers.tex`, and builds **Table 2** (`tables/emp_tab2_illustration.tex`) and **Figure 2** (`figures/emp_fig2_illustration.pdf`).
5. **Tests (`tests/test_v8_m2_runtime_and_empirical.py`):**
   - Verify `sim_primitives` MCSE & paired-contrast math against analytical ground truth and Studies 1–4 outputs.
   - Verify `sanity_oracle` catches planted constant-estimator, `5x`-wrong-SE, and duplicate-arm bugs.
   - Verify `empirical_illustration` runs end-to-end on a synthetic/fixture dataset and produces 100% `\val{}`-locked Table 2 and Figure 2.

#### M2 Exit Gate
- `execute_frozen_candidate()` runs both the Sanity-Oracle-verified Monte Carlo simulation AND the sandboxed real-data empirical illustration, producing Table 1, Table 2, Figure 1, Figure 2, and `sanity_oracle_report.json` with `0` unresolved `\val{}` keys.

---

### Milestone M3 — Epistemic Compiler Unification: Methodology Claim Cards, Display-First Vision Audit & Step `(d3)` Surgical PDF Repair

**Objective:** Close every prose-to-artifact gap by giving methodological manuscripts deterministic `MethodologyClaimCards`, pre-write `Display-First` preview + multimodal vision audits, and V7's iterative Step `(d3)` PDF falsifier-repair loop + fail-closed `release.py` battery.

#### Files to Create / Modify
1. **Deterministic Methodology Claim Cards (`src/research/methodology_claims.py` + `src/claim_ledger.py`):**
   Compile 5 mandatory typed Claim Cards into `claim_ledger.json` for every methodological study:
   - `CLM_METH_PROVENANCE_AND_DEVIATIONS`: binds exact 64-char `protocol_sha256`, `gap_memo_sha256`, `frozen_replications`, and `executed_replications`. If `executed_replications != frozen_replications`, mandates disclosing **both** integers in plain English and explicitly **prohibits** raw boolean identifiers (`exploratory_deviation = TRUE`).
   - `CLM_METH_PAIRWISE_2XMCSE_MATRIX`: lists per-cell paired differences and `exceeds_2x_mcse` verdicts from `sim_primitives.compute_pairwise_contrasts()`, explicitly prohibiting winner claims where `|\Delta| <= 2 * MCSE_delta`.
   - `CLM_METH_NON_WIN_BOUNDARY`: binds the exact DGP cell(s) where simpler baseline methods tie or outperform complex learners (enforcing Boulesteix et al., 2013 neutrality).
   - `CLM_METH_METRIC_AND_ORACLE_INVENTORY`: enumerates the **exact** metric columns present in `results.json` and Table 1/Figure 1 (prohibiting uncomputed metrics like Spearman rank correlation unless actually present in `results.json`, and prohibiting prose from claiming an Oracle arm is excluded from Table 1 if Table 1 includes it).
   - `CLM_METH_EMPIRICAL_SCOPE`: binds real-data `dataset_id`, `raw_n`, `analytic_n`, weight/cluster handling, and mandatory non-causal/illustrative scope where ground truth is unobserved.
2. **Pre-Write Display-First Subgraph Integration (`src/research/phase2_orchestrator.py` ↔ `src/display_subgraph.py`):**
   - Before any manuscript section is drafted, standalone-compile Table 1, Table 2, Figure 1, and Figure 2 into preview PDFs, check for overfull `\hbox`/page overflow, and run `deepseek-flash` multimodal vision audit to detect clipped labels, overlapping legends, or note discrepancies (auto-adjusting font size, wrapping, or landscape orientation before locking `display_schemas.json`).
3. **Venue-Aware LaTeX Assembly + Step `(d3)` Surgical PDF Falsifier Repair + Release Gate:**
   - Render `paper.tex` according to the selected `VenueProfile` (`PSYCHOLOGICAL_METHODS`, `PSYCHOMETRIKA`, `JEBS`, etc., via `templates/paper_template_journal.tex` or clean APA 7 journal preamble).
   - Wire compiled `paper.pdf` + `paper.tex` + `numbers.tex` into `src/pdf_falsifier_repair.py::run_pdf_falsifier_repair_loop()` (`deepseek-flash`, `max_passes=3`, macro-expanded shadow-index quote anchoring, automatic rollback on compile error, and `validate_factual_repair` raw-identifier rejection).
   - Run `src/citation_fidelity.py` (whole-sentence verification against `verified_neighbours_metadata.json` / `references.bib`) and `src/release.py` fail-closed release checks (`0` `[MISSING:]`, `0` `??`, `0` raw `\val{}`, `0` unverified citations, `0` code identifiers in prose).
4. **Tests (`tests/test_v8_m3_epistemic_and_d3.py`):**
   - Replay the 3 exact post-hoc falsifier errors observed in our pre-V8 smoke run (omitted frozen `R=1,900`, Oracle table-exclusion contradiction, Table 1 MCSE note overgeneralization) and verify `MethodologyClaimCards` + Step `(d3)` reduce errors to **`0E` (`CLEAN`)**.

#### M3 Exit Gate
- Live 1-study smoke run (`R = 100` dry run + real-data empirical illustration) passes Display-First vision audit, Step `(d3)` repair loop, `release.py` (`released: true`), and independent post-hoc `v7_falsifier_check.py --provider deepseek --model deepseek-flash` with **`0` errors (`CLEAN`)** at `< $0.35` total API spend.

---

### Milestone M4 — Calibrated Quantitative-Methods Review Gate & Scientific KG v2 Methodological Memory

**Objective:** Resolve the open methods-rubric item in `docs/PHASE2_GAP_DISCOVERY.md` (§6) by building and calibrating a 7-dimension Quantitative-Methods Peer-Review Gate and extending Scientific KG v2 (`src/findings_memory.py`) to store and query methodological findings.

#### Files to Create / Modify
1. **Quantitative-Methods Peer-Review Gate (`src/research/methods_review_gate.py` & `data_registry/calibration/anchors_methods_v8.yaml`):**
   - Scores compiled methodological PDFs on **7 dimensions (1–10 scale)** tailored to *Psychological Methods* / *Psychometrika* / *JEBS* / *Biometrical Journal*:
     1. `estimand_and_identification` (formal definition, assumptions, population truth),
     2. `ademp_design_and_mcse_sizing` (factorial structure, derived `R`, Morris et al. 2019 MCSEs),
     3. `boulesteix_neutrality_and_parity` (zero strawmen, tuning/budget parity, non-win boundary),
     4. `mathematical_and_algorithmic_fidelity` (accurate equations, SE formulas, reference packages),
     5. `empirical_illustration_honesty` (real-data scope, survey weights/clustering, non-causal discipline),
     6. `practitioner_decision_guidance` (actionable regime-specific recommendations & limitations),
     7. `reproducibility_and_provenance` (64-char SHA-256 protocol & memo digests, transparent deviations).
   - Uses median-of-3 review sampling near threshold (`pass_threshold: 6.2`, `dimension_floor: 4.5`), routing routine development checks to `claude-haiku-5-5` / `deepseek-flash` and final release gating to `claude-sonnet-5-5` when `--certify-sonnet` is active.
2. **Calibration Script & Positive/Negative Anchor Suite (`scripts/v8_calibrate_methods_gate.py`):**
   - Calibrates and validates the rubric on:
     - **4 Positive Anchors:** Completed `CLEAN` Studies 1–4 (`Multilevel Fair CATE`, `Plausible Values × Local-SAM`, `Hierarchical Conformal`, `Longitudinal Fairness Under Attrition`).
     - **4 Planted-Flaw Negative Anchors:** Deterministic corrupted variants (N1: strawman baseline with broken SE; N2: `2×MCSE` winner overclaiming across ties; N3: silent post-freeze DGP parameter shift; N4: unsubstantiated causal claim in observational empirical illustration).
   - **Hard Calibration Criterion:** 100% separation (`min(positive_scores) > max(negative_scores)` and all 4 negative anchors fail the gate on their targeted dimension floor).
3. **Scientific KG v2 Methodological Memory (`src/findings_memory.py` + `src/research/auto_gap_discovery.py`):**
   - Add `admit_methodological_finding(...)` (fail-closed: requires `released == True`, `verify_frozen == True`, and `falsifier_errors == 0`).
   - Records structured methodological KG nodes (`study_id`, `gap_type`, `estimand`, `competing_arms`, `dgp_factors`, `winning_regime`, `non_win_regime`, `dataset_illustrated`, `protocol_sha256`).
   - Query `FindingsMemory` automatically inside `discover_methodological_gaps()` so `gap_synthesizer` and `gap_critic` see prior QMARS findings, avoid proposing duplicate studies, and can propose principled follow-up extensions.
4. **Tests (`tests/test_v8_m4_methods_gate_and_kg.py`):**
   - Offline tests verifying 7-D score aggregation, dimension-floor blocking, negative-anchor rejection, fail-closed KG admission, and `discover` KG deduplication.

#### M4 Exit Gate
- Positive vs. negative calibration suite achieves `4/4` positive pass and `4/4` negative rejection; fail-closed KG admission and `discover` deduplication pass all unit tests.

---

### Milestone M5 — 6-Domain V8 Benchmark, Cross-Family Certification & `QMARS v8.0.0` Release

**Objective:** Prove end-to-end generalization of **QMARS `v8.0.0`** across 6 distinct quantitative-methodology subfields (including non-education social/psychological datasets), verify zero regressions on `qmars empirical`, write `V8_REPORT.md` and the rebranded `README.md`, and prepare the `v8.0.0` release.

#### 6-Study V8 Methodological Benchmark Suite (`scripts/v8_qmars_benchmark_runner.py`)

| Cell | Methodological Subfield | Target Venue Profile | Real-Data Empirical Illustration |
| :---: | :--- | :--- | :--- |
| **B1** | Psychometrics / Latent-Variable Measurement | `PSYCHOMETRIKA` | `TIMSS_2023` or `ICCS_2016` |
| **B2** | Clustered / Multilevel Causal Inference | `JEBS` | `Project_STAR` (multi-site clustered RCT) |
| **B3** | Informative Missing Data / Attrition (MAR vs. MNAR) | `PSYCHOLOGICAL_METHODS` | `ECLS_K_1998_99` or `hsls09_public` |
| **B4** | Distribution-Free / Conformal Uncertainty Quantification | `BRM` | `els_2002` or `assistments_0910` |
| **B5** | Complex Survey Design & Replicate Variance Estimation | `STATISTICS_IN_MEDICINE` / `BIOMETRICAL_JOURNAL` | **`ESS_Round_6_2012`** *(non-education cross-national survey)* |
| **B6** | Intensive Longitudinal / Dynamic EMA Modeling | `PSYCHOLOGICAL_METHODS` / `MBR` | **`Leiden_COVID19_EMA`** *(non-education psychological EMA panel)* |

#### Execution Protocol
1. Run `qmars discover` for all 6 benchmark prompts → record `gap_candidates.md` → execute human confirmation gate (`qmars confirm`) with owner approval notes.
2. Run full `R = 1,900` (or target-MCSE-derived `R`) local-CPU simulations + real-data empirical illustrations + Display-First + Step `(d3)` PDF repair loop via `runs/v8_qmars_deepseek_haiku.yaml`.
3. Run independent post-hoc PDF falsifier audits on **both** `deepseek-flash` and `claude-sonnet-5-5` (`--certify-sonnet`) plus the calibrated 7-D Methods Review Gate.
4. Run 1 backward-compatibility smoke check on `python -m qmars empirical` (`runs/v7_deepseek_default.yaml`) to confirm V7 empirical execution remains 100% intact.
5. Author `V8_REPORT.md` (full benchmark metrics, per-cell SHA-256 digests, falsifier counts, 7-D rubric scores, KG admissions, and exact USD cost breakdown) and update `README.md` to **QMARS (`v8.0.0`)**.

#### Formal `QMARS v8.0.0` Release Criteria
- **Release Rate:** `6/6` (100%) methodological benchmark manuscripts compiled and released (`run_status.json: released=true`), `0` `[MISSING:]`, `0` `??`, `0` raw `\val{}`, `0` `citation_subject_missing`, `0` `code_identifier_in_prose`.
- **Falsifier Cleanliness:** **`>= 5/6` (83.3%) `0`-error `CLEAN`** on `deepseek-flash` post-hoc falsifier AND **`>= 5/6` (83.3%) `0`-error `CLEAN`** on independent `claude-sonnet-5-5` native-PDF falsifier.
- **Methods Review Gate:** `6/6` passing the calibrated 7-D Methods Review Gate (`median >= 6.2`, all dimensions `>= 4.5`).
- **Domain Transfer Proof:** Cells **B5** (`ESS_Round_6_2012`) and **B6** (`Leiden_COVID19_EMA`) both pass `CLEAN`, proving domain-general operation beyond educational datasets.
- **Backward Compatibility & Hygiene:** `100%` pass across `tests/test_v7_*.py` and `tests/test_v8_*.py`, `python -m src.host_selftest` green, `scripts/audit_public_paths.py` `0` new findings, and `0` diffs on sealed files.

---

## 5. Projected API Budget Ledger (M0–M5)

Remaining Anthropic Claude balance entering V8: **~$68.50** (of the $100 total budget).

| Milestone | Primary Models | Estimated DeepSeek Spend | Estimated Claude Spend | Total Est. Spend |
| :--- | :--- | :---: | :---: | :---: |
| **M0: Branch Consolidation** | Local git + offline pytest ($0) | $0.00 | $0.00 | **$0.00** |
| **M1: `qmars` CLI & 7 Venues** | Offline pytest + 1 live `discover` smoke | $0.03 | $0.01 (Haiku 5.5) | **$0.04** |
| **M2: Runtime, Oracle & Empirical** | `deepseek-flash` + `claude-haiku-5-5` (2 smoke runs) | $0.25 | $0.04 (Haiku 5.5) | **$0.29** |
| **M3: Claim Cards, Display-First & `d3`** | `deepseek-flash` + `claude-haiku-5-5` (2 full-loop smokes) | $0.45 | $0.06 (Haiku 5.5) | **$0.51** |
| **M4: Methods Rubric Calibration (8 anchors)** | `deepseek-flash` + `claude-haiku-5-5` + 1 Sonnet anchor pass | $0.40 | $2.20 (Haiku + Sonnet) | **$2.60** |
| **M5: 6-Domain V8 Benchmark (`R=1,900` CPU)** | Routine on `deepseek-flash` + `haiku-5-5`; 1 final `--certify-sonnet` pass | $1.60 | $4.20 (Haiku + Sonnet) | **$5.80** |
| **Total Projected M0–M5 Spend** | — | **~$2.73** | **~$6.51** | **~$9.24** |

> **Budget Safety Margin:** Even with 2x contingency for retries, total Claude spend stays under **$13**, preserving **>$55** of the remaining Claude API balance.

---

## 6. Copy-Paste Kickoff Prompt for the New V8 Session

Use the prompt below to start Milestone M0 → M5 cleanly in a new session:

```text
We are upgrading EDM-ARS (`v7.0.0`) to **QMARS Version 8 (`v8.0.0` — Quantitative Methods Automated Research System)** in `repos/edm-ars-public`.

1. First, read the full master plan in `V8_QMARS_PLAN.md` (also tracked at `repos/edm-ars-public/docs/V8_QMARS_PLAN.md`), plus `V7_REPORT.md` and `docs/PHASE2_GAP_DISCOVERY.md`.
2. Strictly enforce all hygiene & budget rules in Section 1 of `V8_QMARS_PLAN.md`:
   - NEVER read or modify sealed/frozen files: `runs/heldout/`, `src/prose_style.py`, `src/prose_heldout_sealed.py`, `src/style_pass.py`, `src/prose_checks.py`, `LSAR-public/config.yaml`.
   - NEVER modify `main`, `v7/architecture`, `phase1j-eval`, or `v7/phase2-study2..4`, and NEVER push unless I explicitly ask.
   - Use `deepseek-flash` + `claude-haiku-5-5` for all routine LLM stages (`runs/v8_qmars_deepseek_haiku.yaml`), local CPU ($0) for all simulations/empirical analyses, never `deepseek-v4-pro`, and reserve `claude-sonnet-5-5` strictly for M4 rubric anchor calibration and M5 final `--certify-sonnet` certification.
3. Execute **Milestone M0** (create `v8/architecture` off `main` @ `d39a5b9`, cherry-pick Studies 2–4 `2d38e92 9723cf6 ce3a183`, merge `v7/phase2-auto-pipeline`, verify sealed files + `host_selftest` + `pytest` + `audit_public_paths.py`) and **Milestone M1** (`qmars/` unified CLI with methodology default + `empirical` and `onboard` subcommands, `QMARS_*` -> `EDM_ARS_*` env fallback, 7 quantitative-methods venue YAML profiles, and M1 tests), committing each milestone cleanly on `v8/architecture`.
```
