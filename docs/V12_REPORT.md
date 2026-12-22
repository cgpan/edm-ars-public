# QMARS Version 12 (`v12.0.0`) Meta-Analysis & Quantitative Research Synthesis Architecture and Live `$0.00` Subscription-CLI Flagship Report

- **System:** `QMARS` (*Quantitative Methods Automated Research System*, `v12.0.0`, Unified Kernel `12.0.0`)
- **Branch:** `v12/meta-analysis-synthesis`
- **Live Subscription-CLI Backend:** `CLAUDE_BACKEND=cli` via `src/claude_cli_backend.py` (`claude -p`, `claude-sonnet-5-6` + `claude-haiku-5-5`, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`, profile `runs/v12_qmars_claude_cli_sonnet_haiku.yaml`)
- **Total Billed API Spend:** **`$0.0000`** (`0` paid API tokens billed across all `M0`--`M6` offline builds, 3-engine CRAN R synthesis suites, `SymPy` symbolic proofs, `PyMuPDF` vector visual geometry audits, AND **`338` `token_usage.jsonl` entries** across both live subscription-CLI flagship studies covering **`$25.2716`** in estimated API-equivalent compute value at `$0.00`).

---

## 1. Architectural Upgrades in QMARS `v12.0.0` (`M0`--`M6`)

QMARS `v12.0.0` adds first-class, publication-grade **Meta-Analysis & Quantitative Research Synthesis** capabilities across both **Mode A — Substantive Research Synthesis (`--track meta_analysis`)** and **Mode B — Methodological Meta-Analysis Simulation & Benchmarking (`--track methodology`)**:

1. **`M0` — Deterministic CRAN Meta-Analysis Environment & Dual Zero-Hallucination Input Regimes (`r_versions.json`, `Dockerfile.sandbox_r4`, `r_helpers/export_metadat_corpus.R`, `data_registry/datasets/meta_*.yaml`, `src/meta_onboard.py`, `src/meta_pdf_extractor.py`):**
   - **Pure-CRAN Environment (Zero `OpenMx`/JAGS/Stan):** Integrates `metafor` (`5.2.1`), `metadat` (`1.6.0`), `clubSandwich` (`0.7.1`), `lavaan` (`0.7.3`), `netmeta` (`2.9.0`), and `weightr` (`2.0.2`) for 100% deterministic Apple Silicon and Linux Docker builds.
   - **Input Regime A (Structured Coded Effect-Size & Correlation Tables):** Registers 7 Tier-1 meta-analysis contracts (`meta_konstantopoulos2011`, `meta_bangertdrowns2004`, `meta_assink2016`, `meta_bcg_clinical`, `meta_craft2003_masem`, `meta_becker2007_masem`, `meta_hasselblad1998_nma`) plus `python -m qmars onboard --meta-table <csv/xlsx>` for user-coded synthesis sheets.
   - **Input Regime B (PRISMA 2020 Screening & Full-Text PDF Extraction):** `src/meta_pdf_extractor.py` enforces strict integer conservation in `prisma_flow.json` (`identified - duplicates == screened`, `screened - excluded_title_abs == full_text_assessed`, `full_text_assessed - sum(reasons) == included_K`) and dual-pass full-text PDF extraction writing `{pdf_sha256, page, table_or_verbatim_quote, raw_stats, computed_es}` to `extraction_audit.json`, gated by `python -m qmars confirm-coding` (zero abstract-only guessing).
2. **`M1` — Certified Effect-Size Calculus, Polarity Guard & 3-Engine CRAN Synthesis Suite (`src/meta_effect_calculus.py`, `r_helpers/meta_analysis_engine.R`, `src/meta_analysis_engine.py`, `r_helpers/cran_batch_estimators.R`):**
   - **Effect-Size Calculus & Polarity Guard:** Exact Python + `metafor::escalc` parity (`< 1e-8`) across Cohen's $d$, Hedges' unbiased $g$ ($J(\text{df})$), pre-post $d_{\text{ppc2}}$, Hedges (2007) cluster-RCT ICC design-effect variance adjustment, Fisher's $z \leftrightarrow r$ (+ psychometric unreliability attenuation correction), $\ln \text{OR}$, $\ln \text{RR}$, $\text{RD}$ (`0.5` continuity + `rma.glmm` sensitivity), $\ln \text{HR}$, and a mandatory `OutcomePolarityHarmonizer` (`higher_is_beneficial`).
   - **Engine 1 — Pairwise Univariate HKSJ & 3-Level CHE + `clubSandwich` CR2 RVE (Pustejovsky & Tipton 2022):** Imputes block-diagonal sampling covariance $V(\rho)$ (`\rho = 0.60` default + mandatory sweep `\rho \in \{0.0, 0.2, 0.4, 0.6, 0.8\}`), fits `metafor::rma.mv(yi, V, random = ~ 1 | study_id / es_id)`, computes `clubSandwich` CR2 Satterthwaite SEs/CIs and omnibus HTZ moderator tests (flagging `df_Satt < 4.0`), profile-likelihood CIs for `\hat{\tau}, \hat{\omega}`, Cheung multilevel `I^2`, **95% Prediction Intervals**, and a **4-Method Publication-Bias Triangulation Battery** (Pustejovsky-Rodgers variance-stabilized / CR2 Egger, Vevea-Hedges 3PSM `metafor::selmodel`, PET-PEESE, and Mathur-VanderWeele $s$-value / non-affirmative attenuation) + leave-one-study-out & Cook's $D$.
   - **Engine 2 — Two-Stage Meta-Analytic SEM (TSSEM / MASEM via Native `metafor::rcalc` + `lavaan` WLS):** Pools correlation matrices in Stage 1 (`metafor::rcalc` + multivariate `rma.mv`) to obtain `\hat{r}` and asymptotic covariance `\hat{V}_r`, and fits confirmatory path/mediation/factor models in Stage 2 (`lavaan` WLS with `NACOV = V_r`), emitting CFI, TLI, RMSEA, SRMR, and Monte-Carlo indirect-effect CIs.
   - **Engine 3 — Frequentist Graph-Theoretical Network Meta-Analysis (`CRAN::netmeta`):** Fits random-effects multi-arm contrast NMA, design-by-treatment global inconsistency (`decomp.design`), local node-splitting (`netsplit`), and treatment ranking $P$-scores.
   - **Methodological Benchmark Wrappers:** Exposes `metafor_che_cr2`, `metafor_3level_reml`, `metafor_naive_uni_hksj`, `metafor_3psm`, and `metafor_pet_peese` in `r_helpers/cran_batch_estimators.R` and `src/research/reference_packages.py` for `R = 1,900` Monte Carlo benchmarks.
3. **`M2` — Tamper-Evident `frozen_meta_protocol.json` Lock & `SymPy` Meta-Analysis Propositions (`qmars/meta_analysis.py`, `src/research/symbolic_proof_verifier.py`, `qmars/provenance_dag.py`):**
   - Cryptographically locks PICO/PECO scope, primary effect metric, synthesis mode (`pairwise_che | masem | nma`), pre-specified moderators, `\rho` sensitivity grid, and publication-bias battery into `frozen_meta_protocol.json`, verified by `python -m qmars verify-pipeline`.
   - Expands built-in `SymPy` symbolic propositions from `7 -> 9`: (8) `smd_variance_artifactual_egger_covariance` (proving nonzero artifactual covariance between SMD $g$ and plug-in variance $v_g$ under null publication bias, justifying Pustejovsky-Rodgers modified precision $W^*$), and (9) `dependent_effects_naive_variance_deflation` (proving the $1 + (m - 1)\rho$ variance-deflation / Type-I-error inflation factor under ignored within-study dependence).
4. **`M3` — Publication-Grade Synthesis Tables 1--4 & Vector Graphics Grammar (`src/meta_displays.py`):**
   - Emits 4 100% `\val{}`-locked unclipped `booktabs` tables (`meta_tab1_characteristics.tex`, `meta_tab2_primary_pooled.tex`, `meta_tab3_moderators.tex`, `meta_tab4_bias_sensitivity.tex`) and 4 deterministic vector PDFs audited by `PyMuPDF` `audit_pdf_visual_geometry` (`meta_fig1_prisma.pdf`, `meta_fig2_forest.pdf` with summary diamond + outer **95% PI whiskers** and automatic `M > 40` appendix pagination `meta_fig_a1_forest_p*.pdf`, `meta_fig3_funnel_contours.pdf` / NMA network+league / MASEM path+heatmap, and `meta_fig4_sensitivity.pdf`).
5. **`M4` — Synthesis Venue Profiles, 95-Work Seminal Citation KB, `CLM_META_*` Claim Cards & 7 Runtime Skills (`data_registry/venues/`, `data_registry/canonical_method_citations.yaml`, `src/meta_claim_cards.py`, `skills/`):**
   - Adds pure 7-bit ASCII venue profiles and `venue_norms_v10.yaml` contracts for **`RESEARCH_SYNTHESIS_METHODS` (`RSM`)**, **`PSYCHOLOGICAL_BULLETIN` (`PSYCH_BULL`)**, and **`REVIEW_OF_EDUCATIONAL_RESEARCH` (`RER`)**.
   - Expands `canonical_method_citations.yaml` to `95` verified foundational works (adding Hedges 1981, DerSimonian & Laird 1986, Hedges et al. 2010, Viechtbauer 2010, Cheung 2014, Tanner-Smith & Tipton 2014, IntHout et al. 2016, Borenstein et al. 2017, Pustejovsky & Rodgers 2019, Pustejovsky & Tipton 2022, Vevea & Hedges 1995, Stanley & Doucouliagos 2014, Mathur & VanderWeele 2020, Appelbaum et al. 2018 MARS, Page et al. 2021 PRISMA 2020, Rücker 2012 `netmeta`, Cheung & Chan 2005 TSSEM).
   - Compiles 5 deterministic `CLM_META_*` Epistemic Claim Cards (`PRISMA_SCOPE_AND_DENOMINATORS`, `DEPENDENCE_CHE_CR2_AND_DF`, `HETEROGENEITY_PI_VS_I2`, `MODERATOR_ECOLOGICAL_BOUNDARY`, `PUBLICATION_BIAS_TRIANGULATION`) and registers 7 acyclic runtime `SKILL.md` units (`94` total skills, `0` DAG cycles).
6. **`M5` — Unified CLI Subcommands, Calibrated 7-D Meta-Analysis Review Gate & 3-Referee Synthesis `R&R` (`qmars/cli.py`, `src/research/meta_review_gate.py`, `qmars/rr_loop.py`, `scripts/v7_falsifier_check.py`):**
   - Extends `qmars` CLI with `--track meta_analysis --synthesis-mode pairwise_che|masem|nma`, `extract-effects`, `confirm-coding`, `--meta-table` onboarding, native `--text-mode` falsifier support for `meta_analysis` bundles, sequential `concurrency = 1` 3-sample 7-D `score_meta_analysis_study` (`anchors_meta_v12.yaml`), and dedicated 3-Referee synthesis personas (*Research Synthesis Statistician*, *PRISMA/MARS & Coding Auditor*, *Forest/Funnel Visual & Falsifier Editor*) in `revise-rr`.

---

## 2. Cross-Generation Trajectory (`V8` -> `V9` -> `V10` -> `V11` -> `V12-Live`)

| Generation | Tracks & Venues Certified | Strict Parity `PASS` Rate | Mean Venue Parity | Perfect `10.00 / 10` (`0` Warn) | Mean 7-D Sonnet Score | `PyMuPDF` Visual Errors | `SymPy` Proofs | W3C PROV (`verify-pipeline`) | Billed Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V8` (`B1`--`B6`)** | `6` method | `0 / 6` (`0%`) | `0.00 / 10` | `0 / 6` | `5.840 / 10` | Unaudited | None | Partial | Paid API |
| **`V9` (`M1`--`M3`, `E1`--`E3`)** | `3` method + `3` emp | `0 / 6` (`0%`) | `1.20 / 10` | `0 / 6` | `6.180 / 10` | `10^{13}` singular CI | None | `6 / 6` | Paid API |
| **`V10` (`C1` + `C2` + `E3_C2`)** | `8` core + `1` note | `8 / 8` (`100%`) | `9.87 / 10` | `5 / 8` | `6.820 / 10` | `55` tick overlaps | None | `9 / 9` (`100%`) | Paid API |
| **`V11-Live` (Wave 1 + Wave 2)** | `10` method + empirical venues | `10 / 10` (`100%`) | `10.00 / 10` | `10 / 10` (`100%`) | `7.510 / 10` (`7` live) | `0` errors (`55 -> 0`) | `7` props (`PASS`) | `10 / 10` (`100%`) | **`$0.0000`** |
| **`V12-Live` (Meta-Analysis + Synthesis Methods)** | **`3` tracks (`meta_analysis`, `methodology`, `empirical`)**; new live **`PSYCHOLOGICAL_BULLETIN`** & **`RESEARCH_SYNTHESIS_METHODS`** (`12` certified venues total) | **`2 / 2` new (`12 / 12` cumulative, `100%`)** | **`10.00 / 10`** | **`2 / 2` (`100%`, `0` err, `0` warn)** | **`7.493 / 10`** (`7.800` Mode A + `7.186` Mode B) | **`0` errors (`10 / 10` vector PDFs)** | **`9` props (`PASS`, `100%`)** | **`2 / 2` (`100%`)** | **`$0.0000`** |

---

## 3. Live Zero-Cost Subscription-CLI Flagship Certification Matrix (`$0.0000` Billed)

Both V12 live certification studies ran end-to-end over `CLAUDE_BACKEND=cli` (`claude-sonnet-5-6` + `claude-haiku-5-5`, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`) with `$0.000000` billed cost across `338` ledgered CLI invocations:

| # | Flagship Bundle | Mode & Target Journal (`VenueProfile`) | Dataset / Simulation Scope | Scale (Pages / Words / Abs / Refs / Eqs) | `compare-venues --strict` | `--text-mode` Sonnet 5.6 Falsifier | `PyMuPDF` Visual Gate | 3-Sample 7-D Review Gate (`claude-sonnet-5-6`) | Live 3-Referee `revise-rr` & `RESPONSE_TO_REVIEWERS.pdf` | `SymPy` `verify-theory` & W3C `verify-pipeline` |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `output/v12_live_cli_campaign/MA_V12_PSYCH_BULL_ASSINK/candidates/candidate_01` | **Mode A (`--track meta_analysis`)** / *Psychological Bulletin* (`PSYCHOLOGICAL_BULLETIN`) | `meta_assink2016` ($K = 17$ studies, $M = 100$ dependent juvenile disorder-recidivism effects; 3-level CHE + `clubSandwich` CR2 RVE, $\rho \in [0, 0.8]$, 4-method bias battery) | `53` pp / `11,487` w (`11,200` med) / `167` abs / `57` refs / `13` eqs | **`10.00 / 10` (`PASS`, `0`E / `0`W)** | **`CLEAN` (`0` errors)** | **`PASS` (`0` errors across `7` figures)** | **`PASS` (`7.800 / 10` median, `0` failed dims)** | **`READY_FOR_ACCEPTANCE` (`10 / 10` items resolved)** | **`PASS` (`2 / 2` props) & `PASS` (`38` art. / `201` `\val{}`)** |
| **2** | `output/v12_live_cli_campaign/M_V12_RSM_BENCHMARK/candidates/candidate_01_che_rve_3level_3psm_petpeese_12cell_benchmark` | **Mode B (`--track methodology`)** / *Research Synthesis Methods* (`RESEARCH_SYNTHESIS_METHODS`) | `40`-cell crossed factorial Monte Carlo benchmark ($R = 1,900$, `304,000` fits: `CHE-CR2` vs. `3-level REML` vs. `3PSM` vs. `PET-PEESE`) + empirical illustration on `meta_konstantopoulos2011` ($M = 56, K = 11$) | `33` pp / `8,979` w (`8,900` med) / `188` abs / `43` refs / `16` eqs | **`10.00 / 10` (`PASS`, `0`E / `0`W)** | **`CLEAN` (`0` errors)** | **`PASS` (`0` errors across `3` figures)** | **`PASS` (`7.186 / 10` post-R&R; `7.486` pre-R&R, `0` failed dims)** | **`READY_FOR_ACCEPTANCE` (`11 / 11` items resolved)** | **`PASS` (`3 / 3` props + custom `verify_theory.py`) & `PASS` (`39` art. / `895` `\val{}`)** |

### Key Substantive & Methodological Findings Verified in the Flagship Bundles

- **Flagship 1 (*Psychological Bulletin*, `meta_assink2016`, $K = 17, M = 100$):** Under the primary 3-level CHE + `clubSandwich` CR2 Satterthwaite model ($\rho = 0.60$), juvenile mental health disorders are positively associated with subsequent recidivism ($\hat{g} = 0.368$, $\text{CR2 } SE = 0.097$, $t(14.53) = 3.79$, $p = .0019$, 95% CI $[0.160, 0.575]$), with substantial dispersion ($\hat{\tau} = 0.284$, $\hat{\omega} = 0.393$, $I^2_{\text{total}} = 91.32\%$) yielding a **95% Prediction Interval of $[-0.690, 1.425]$** that spans negative to strongly positive study contexts, stable pooled point estimates across $\rho \in [0.0, 0.8]$ ($\hat{g} \in [0.351, 0.371]$), and candid Mathur-VanderWeele worst-case non-affirmative attenuation ($\hat{g}_{\text{non-aff}} = 0.036$, 95% CI $[-0.145, 0.217]$).
- **Flagship 2 (*Research Synthesis Methods*, `40`-cell $R = 1,900$ benchmark + `meta_konstantopoulos2011`):** Demonstrates regime-conditional trade-offs across dependence-oriented (`CHE-CR2`, `3-level REML`) and selection-oriented (`3PSM`, `PET-PEESE`) workflows: without selective reporting, `CHE-CR2` maintains nominal 95% Satterthwaite coverage while independence-assuming `3PSM` under-covers severely under high within-study correlation; under severe matched-cutpoint selection, `3PSM` achieves lower RMSE than unadjusted `CHE-CR2` but degrades sharply when the true selection threshold shifts ($c = 1.645$ vs. $1.960$). On `meta_konstantopoulos2011` ($M = 56$ schools in $K = 11$ districts), the vectorized Newton REML / Bell-McCaffrey CR2 / Vevea-Hedges 3PSM implementation matches `CRAN::metafor` (`5.2.1`) + `CRAN::clubSandwich` (`0.7.1`) to 6 decimal places ($\hat{g}_{\text{CHE-CR2}} = 0.184713, SE = 0.084458$; $\hat{g}_{\text{3PSM}} = 0.280946, SE = 0.078887$).

---

## 4. Offline Verification & Hygiene Scorecard (`$0.00`)

- **V12 + V11 Pytest Suite (`tests/test_v12_meta_analysis_suite.py`, `tests/test_claude_cli_backend.py`, `tests/test_v11*.py`):** **`59 / 59` passed** (covering all 3 CRAN synthesis engines, effect-size calculus + cluster-RCT ICC adjustment + polarity guard, CSV/XLSX `--meta-table` onboarding, PRISMA conservation + dual-pass PDF provenance & zero-hallucination gate, `SymPy` propositions `1`--`9`, synthesis Tables 1--4 & Figures 1--4 `PyMuPDF` geometry, 7-D Meta-Analysis Review Gate, and `verify-pipeline` tamper detection).
- **Static & Runtime Hygiene:** `ruff check qmars/ src/ tests/` (`0` warnings/errors), `python -m src.host_selftest` (`10 / 10` checks `OK`), `python scripts/r_preflight.py` (`R PREFLIGHT OK`), `python scripts/scan_sandbox_imports.py` (`OK`), pure 7-bit ASCII across all `data_registry/` YAMLs and `skills/**/meta-*/SKILL.md` (`94` acyclic skills), and `python scripts/audit_public_paths.py` (`0` findings).

---

## 5. V12 CLI Quick Reference (`$0.00` Offline & Subscription-CLI Commands)

```bash
# 1. Substantive Meta-Analysis (Mode A: pairwise_che | masem | nma) over subscription CLI ($0.00 billed)
export CLAUDE_BACKEND=cli CLAUDE_CLI_MAX_CONCURRENCY=1 CLAUDE_ALLOW_PAID_FALLBACK=false
python -m qmars discover \
  --track meta_analysis \
  --synthesis-mode pairwise_che \
  --dataset meta_assink2016 \
  --venue PSYCHOLOGICAL_BULLETIN \
  --prompt "Synthesize dependent effect sizes on juvenile mental health disorders and recidivism using 3-level CHE + CR2 RVE" \
  --work-dir output/my_meta_synthesis \
  --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml
python -m qmars confirm --work-dir output/my_meta_synthesis --select 1
python -m qmars run --work-dir output/my_meta_synthesis --venue PSYCHOLOGICAL_BULLETIN --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml

# 2. Onboard a user-coded CSV/XLSX effect-size sheet or verify full-text PDF extractions
python -m qmars onboard --meta-table my_coded_effects.csv --dataset-id custom_meta --out-dir output/onboarded_meta
python -m qmars extract-effects --work-dir output/my_pdf_meta --pdf-corpus-dir path/to/fulltext_pdfs
python -m qmars confirm-coding --work-dir output/my_pdf_meta

# 3. Live 3-Referee R&R revision, strict venue parity, SymPy proofs & W3C PROV verification
python -m qmars revise-rr --run-dir <candidate_dir> --venue PSYCHOLOGICAL_BULLETIN --track meta_analysis --live-llm --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml
python -m qmars compare-venues --run-dir <candidate_dir> --strict
python -m qmars verify-theory --run-dir <candidate_dir>
python -m qmars verify-pipeline --run-dir <candidate_dir>
```
