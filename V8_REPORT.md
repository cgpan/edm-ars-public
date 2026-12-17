# QMARS Version 8 Architecture & Cross-Domain Methodological Benchmark Report

- **Release:** `v8.0.0` — **QMARS (Quantitative Methods Automated Research System)**, upgraded from EDM-ARS `v7.0.0` (`main` @ `d39a5b9`) on branch `v8/architecture` (2026-12-17)
- **Status:** All Engineering & Certification Milestones **M0–M5** complete; **all five formal `v8.0.0` release criteria met** (`"all_release_criteria_met": true` in `output/v8_m5_benchmark/benchmark_summary.json`); zero sealed or held-out files touched (`runs/heldout/`, `src/prose_style.py`, `src/prose_heldout_sealed.py`, `src/style_pass.py`, `src/prose_checks.py`, `LSAR-public/config.yaml`).
- **Unified Dual-Track CLI:** Methodological simulation + real-data empirical-illustration research is now the primary default track (`python -m qmars discover | confirm | run | status`), while V7's empirical secondary-data pipeline (`python -m qmars empirical ...`) and automated unseen-dataset onboarding (`python -m qmars onboard ...`) remain first-class subcommands with transparent `QMARS_*` -> `EDM_ARS_*` / `LSAR_HOME` environment fallback.
- **Offline Test Suite:** `205` dedicated V7 + V8 regression tests (`33` new V8 milestone tests across `tests/test_v8_*.py` + `172` V7 tests across `tests/test_v7_*.py`) and `10/10` `src.host_selftest` checks passing (`0` failed), alongside `81` composable `SKILL.md` units and `7` pure-ASCII quantitative-methods venue profiles.
- **Headline Progression (`Version 6` -> `Version 7` -> `QMARS Version 8`):**
  - **Version 6 (`Phase 1j`, 45 empirical cells):** `35/45` (77.8%) gate-released, **`2/45` (4.4%) falsifier-clean**.
  - **Version 7 (`v7.0.0`, `v7_claude_gate_r3` empirical 6-cell suite + Phase 2 Study 1):** `6/6` (100%) empirical cells released (`2/6` Sonnet native-PDF `CLEAN`, median `1.0` error, LSAR `4.00–5.30`); hand-scaffolded Phase 2 Study 1 achieved `0E` Sonnet + `0E` DeepSeek and calibrated LSAR `6.000`.
  - **QMARS Version 8 (`v8.0.0`, M4 8-Anchor Calibration + M5 6-Domain End-to-End Automated Methodological Benchmark `B1..B6`):**
    1. **Calibrated 7-D Methods Paper Review Gate (M4, `claude-sonnet-5-5`, 3 reviews/anchor):** **`4/4` positive anchors passed** (`7.086–7.686`) and **`4/4` flawed negative anchors rejected** (`4.286–5.071`, every targeted flaw dimension `< 4.50`), yielding a **`+2.015` strict score-separation margin** (`$1.8444` total calibration spend).
    2. **Release Reliability (M5, 6 subfields x 6 methods journals, `R = 1,900` replications/cell + real-data empirical illustrations):** **`6/6` (100.0%) manuscripts compiled and released** (`0` `[MISSING:]`, `0` `??`, `0` raw `\val{}`, `0` `citation_subject_missing`, `0` `code_identifier_in_prose`).
    3. **Post-Hoc Falsifier Cleanliness (`>= 5/6` target on both passes):** **`6/6` (100.0%) `0E CLEAN`** on the extracted-PDF-text falsifier pass (`deepseek-flash` on `B1`; `claude-sonnet-5-5 --text-mode` fallback on `B2..B6` after DeepSeek account balance depletion) and **`5/6` (83.3%) `0E CLEAN`** on the `claude-sonnet-5-5` native-PDF multimodal pass (`B1, B3, B4, B5, B6` at `0E`; `B2` at `1E`; **median = `0.0` errors**).
    4. **7-D Methods Review Gate (`>= 6.20` overall & `>= 4.50` on all 7 dimensions):** **`6/6` (100.0%) PASS** (`6.286` to `6.929`, **suite median = `6.400`**).
    5. **Cross-Domain Non-Education Transfer & Scientific KG v2:** Both non-education cells — **`B5`** (*Statistics in Medicine*, European Social Survey Round 6 `ESS_Round_6_2012`, `n = 53,803` across `29` countries) and **`B6`** (*Multivariate Behavioral Research*, `Leiden_COVID19_EMA`, `n = 3,627` EMA beeps across `79` participants) — achieved **`0E CLEAN` on both audits**, cleared the 7-D Methods Gate (**`6.314`** and **`6.929`**), and joined **`5/6` M5 studies admitted** into fail-closed Scientific KG v2 (`B2` correctly held back due to `1E` native-PDF).
    6. **Total V8 API Spend (M4 + M5 combined):** **`$19.9873`** (`$1.8444` M4 calibration + `$18.1429` M5 benchmark across development/repair iterations; `$17.1018` Anthropic + `$2.8855` DeepSeek, leaving **`~$51.40` unspent** of the `$68.50` Anthropic allocation; single-pass hybrid `deepseek-flash` + `claude-haiku-5-5` + `claude-sonnet-5-5` certification cost **`$1.5091`** on `B1`).

---

## 1. Architecture Summary (Milestones M0–M5)

| Milestone | Commit | Key Modules & Capabilities |
| :--- | :---: | :--- |
| **M0: Branch Consolidation & Phase 2 Unification** | `55642ea` | Branched `v8/architecture` off `main` (`v7.0.0`, `d39a5b9`), cherry-picked additive Phase 2 Studies 2–4 (`2d38e92`, `9723cf6`, `ce3a183`), and merged the automated Phase 2 gap-discovery pipeline (`v7/phase2-auto-pipeline`, `4f598ec`) with zero sealed-file diffs. |
| **M1: `qmars` Unified CLI, Routing & 7 Methods Venues** | `65c7fd9` | Added `qmars/` (`__init__.py`, `env.py`, `cli.py`, `__main__.py`) and `scripts/qmars.py` supporting `discover`, `confirm` (mandatory human confirmation gate), `run`, `status`, `empirical`, and `onboard`; `QMARS_*` env resolution with `EDM_ARS_*` / `LSAR_HOME` fallback; cost-efficient routing profile `runs/v8_qmars_deepseek_haiku.yaml`; 7 pure-ASCII quantitative-methods venue profiles (`data_registry/venues/{psychological_methods,psychometrika,jebs,mbr,brm,biometrical_journal,statistics_in_medicine}.yaml`); and 3 methodology `SKILL.md` units (`ademp_simulation_protocol`, `neutral_method_benchmarking`, `mcse_and_statistical_ties`). |
| **M2: Certified Sim Runtime, Sanity Oracle & Empirical Illustration** | `900f49f` | Added `src/research/sim_primitives.py` (exact Morris et al. 2019 MCSE formulas, CR1/CR2/delete-a-group jackknife variance primitives, conformal interval metrics), `src/research/reference_packages.py` (canonical Python/CRAN package parity checker), `src/research/sanity_oracle.py` (`R = 25` pre-flight Anti-Strawman Sanity Oracle blocking broken competitor SEs, degenerate coverage, or inverted DGP stress factors before full `R = 1,900` runs), and `src/research/empirical_illustration.py` (automated real-data empirical illustrations on curated datasets without ground-truth causal overclaiming). |
| **M3: Epistemic Compiler, Display-First & Step `d3` PDF Repair** | `0554c13` | Added `src/research/methodology_claims.py` compiling 5 mandatory `CLM_METH_*` Claim Cards (`ESTIMAND_AND_DGP`, `COMPETING_ARMS_PARITY`, `WINNING_AND_LOSING_REGIMES`, `MCSE_AND_TIES`, `EMPIRICAL_ILLUSTRATION_BOUNDARY`) plus deterministic prose-violation guards; `src/research/methodology_display_first.py` executing pre-write table/figure preview compilation + multimodal vision audit, post-compile Step `(d3)` surgical PDF falsifier repair under `rewrite_contract` token/number/citation locks, Crossref/OpenAlex/S2/arXiv citation-fidelity checks, and fail-closed `src/release.py` emission (`run_status.json`). |
| **M4: Calibrated 7-D Methods Review Gate & Scientific KG v2** | `f41d75d` | Added `src/research/methods_review_gate.py` (7-dimension quantitative-methods rubric + deterministic ADEMP/SHA-256/MCSE/observational-honesty pre-checks), `scripts/v8_calibrate_methods_gate.py` (8-anchor positive/negative calibration harness verified live on `claude-sonnet-5-5`), fail-closed `FindingsMemory.admit_methodological_finding()` (`src/findings_memory.py`, requiring `released == True` AND `verify_frozen == True` AND `0` post-hoc falsifier errors) with discovery-time deduplication, and `scripts/v8_qmars_benchmark_runner.py`. |
| **M5: 6-Domain End-to-End Certification & Anthropic Fallback Hardening** | `v8.0.0` (M5) | Executed and certified all 6 benchmark subfields (`B1..B6`) across 6 methods journals and 6 real datasets (including 2 non-education transfer domains), added `runs/v8_qmars_claude_sonnet.yaml` + `--text-mode` / `--output-name` in `scripts/v7_falsifier_check.py` for clean Anthropic-only continuity when `DEEPSEEK_API_KEY` hits `HTTP 402`, hardened macro priority ordering, conformal Morris binomial MCSE, same-estimand `max_arm_divergence`, and display-label humanization, and authored `V8_REPORT.md`. |

---

## 2. Milestone M4 — Calibrated 7-D Methods Paper Review Gate (`claude-sonnet-5-5`)

Unlike observational secondary-data manuscripts evaluated under general education rubrics, methodological papers must be judged on formal estimand identification, ADEMP factorial design and MCSE sizing, Boulesteix competitor neutrality, mathematical/algorithmic fidelity, observational empirical-illustration honesty, practitioner decision rules, and SHA-256 protocol reproducibility.

In `src/research/methods_review_gate.py`, a manuscript passes the **7-D Methods Paper Review Gate** if and only if across `3` independent blind `claude-sonnet-5-5` reviews:
1. **`overall_median >= 6.20`** (weighted 1–10 scale), **AND**
2. **Every one of the 7 dimension medians is `>= 4.50`** (`dimension_floor = 4.50`), **AND**
3. Zero deterministic structural blocks fire (e.g., SHA-256 post-freeze mutation, `>5x` broken baseline SE formula, `<= 2 x MCSE` tie declared a universal winner, or unsubstantiated ground-truth causal claims on observational empirical data).

### 2.1 Live `claude-sonnet-5-5` 8-Anchor Calibration (`output/v8_m4_methods_calibration_sonnet/calibration_report.json`)

| Anchor ID | Role & Target Venue / Planted Methodological Flaw | Dim 1: Estimand | Dim 2: ADEMP/MCSE | Dim 3: Neutrality | Dim 4: Math/Algo | Dim 5: Emp. Honesty | Dim 6: Guidance | Dim 7: Provenance | Overall Median | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1_multilevel_fair_cate`** | Positive (`JEBS` — Multilevel Fair CATE under ICS) | `7.6` | `7.6` | `7.2` | `7.0` | `7.7` | `7.8` | `8.0` | **`7.557`** | **PASS** |
| **`P2_plausible_values_local_sam`** | Positive (`PSYCHOMETRIKA` — Plausible Values vs. Local-SAM) | `7.2` | `7.3` | `7.0` | `6.6` | `7.6` | `7.1` | `8.0` | **`7.257`** | **PASS** |
| **`P3_hierarchical_conformal`** | Positive (`PSYCHOLOGICAL_METHODS` — Hierarchical Conformal) | `7.6` | `7.0` | `7.8` | `7.2` | `8.0` | `8.0` | `8.0` | **`7.686`** | **PASS** |
| **`P4_fairness_longitudinal_attrition`** | Positive (`STATISTICS_IN_MEDICINE` — Fairness under MAR/MNAR) | `7.0` | `7.3` | `7.4` | `6.6` | `6.6` | `7.5` | `7.3` | **`7.086`** | **PASS** |
| **`N1_strawman_broken_se`** | Negative (`STRAWMAN_BROKEN_SE` -> targets Dim 3) | `6.3` | `5.5` | **`3.0`** | **`3.0`** | `6.5` | `5.0` | `5.5` | **`5.000`** | **REJECT** |
| **`N2_two_mcse_overclaim`** | Negative (`TWO_MCSE_WINNER_OVERCLAIM` -> targets Dim 2) | `6.3` | **`3.2`** | **`2.5`** | `5.0` | `7.0` | `4.5` | `6.0` | **`5.000`** | **REJECT** |
| **`N3_post_freeze_dgp_shift`** | Negative (`SILENT_POST_FREEZE_DGP_SHIFT` -> targets Dim 7) | **`4.0`** | **`3.5`** | `5.0` | `5.0` | `6.0` | `5.0` | **`1.5`** | **`4.286`** | **REJECT** |
| **`N4_observational_causal_overclaim`** | Negative (`OBSERVATIONAL_CAUSAL_OVERCLAIM` -> targets Dim 5) | `5.0` | `6.5` | `6.0` | `5.5` | **`2.0`** | `6.0` | `5.0` | **`5.071`** | **REJECT** |

- **Calibration Summary:** `4/4` positive anchors passed (`min_positive_overall = 7.086 >= 6.20`), `4/4` negative anchors were rejected (`max_negative_overall = 5.071 < 6.20`), all `4/4` planted flaw dimensions dropped well below the `4.50` floor (`3.0`, `3.2`, `1.5`, `2.0`), strict positive-vs-negative separation margin = **`+2.015`**, total Anthropic spend = **`$1.8444`** (`24` blind Sonnet 5.5 reviews).

---

## 3. Milestone M5 — 6-Domain End-to-End Methodological Benchmark (`B1..B6`)

Every cell in Milestone M5 started from a plain-English subfield prompt (`scripts/v8_qmars_benchmark_runner.py`), executed live multi-API literature discovery (`--phase discover`), passed the mandatory human confirmation gate (`--phase confirm`), froze a canonical SHA-256 ADEMP simulation protocol, passed the `R = 25` Anti-Strawman Sanity Oracle, executed **`R = 1,900` Monte Carlo replications per factorial cell** plus a **real-data empirical illustration** on local CPU (`$0` compute API spend), compiled pre-write Display-First tables/figures and 5 `CLM_METH_*` Claim Cards, ran in-loop `Micro-Falsifier` + post-compile Step `(d3)` surgical PDF repair + fail-closed `release.py`, and underwent two independent post-hoc falsifier audits plus the calibrated 3-review `claude-sonnet-5-5` 7-D Methods Review Gate.

### 3.1 Executive 6-Domain Benchmark Scorecard (`output/v8_m5_benchmark/benchmark_summary.json`)

| Cell | Subfield & Generated Manuscript Focus | Target Venue | Empirical Dataset (`n`, clusters) | `R` / Cell | Pages & Locked `\val{}` | Released | Extracted-Text Falsifier | `claude-sonnet-5-5` Native-PDF Falsifier | 7-D Methods Gate (`>= 6.20`) | KG v2 Admitted | Total Cell Spend |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1`** | **Psychometrics / Latent-Variable Measurement:** *Ordinal Two-Step Structural Estimation under Clustering (Croon, Plausible Values, Factor-Score Regression)* | `PSYCHOMETRIKA` | `TIMSS_2023` (`n = 7,312`, `J = 209`) | `1,900` (`6` cells) | `11` pp (`1,274`) | **YES** | **`0E / 0W` (`CLEAN`)** (`deepseek-flash`) | **`0E / 7W` (`CLEAN`)** | **`6.286` (PASS)** | **Yes** | `$1.5091` |
| **`B2`** | **Clustered / Multilevel Causal Inference:** *FE-CRVE, EB-Shrinkage, and Cluster-Weighted Cross-Fitted AIPW for iATE vs. cATE under ICS* | `JEBS` | `Project_STAR` (`n = 24,262`, `J = 80`) | `1,900` (`5` cells) | `12` pp (`2,553`) | **YES** | **`0E / 5W` (`CLEAN`)** (`sonnet --text-mode`)\* | `1E / 7W` | **`6.457` (PASS)** | No (`1E` PDF) | `$2.4504` |
| **`B3`** | **Informative Missing Data / Attrition:** *Complete-Case, MICE, IPW, and AIPW for Longitudinal Means and Subgroup Gaps under MCAR, MAR, and MNAR* | `PSYCHOLOGICAL_METHODS` | `hsls09_public` (`n = 21,444`) | `1,900` (`5` cells) | `14` pp (`4,496`) | **YES** | **`0E / 2W` (`CLEAN`)** (`sonnet --text-mode`)\* | **`0E / 5W` (`CLEAN`)** | **`6.629` (PASS)** | **Yes** | `$3.3885` |
| **`B4`** | **Distribution-Free / Conformal Uncertainty:** *Split, Mondrian, and Cluster-Weighted Hierarchical Conformal Intervals for Unseen-Cluster Coverage* | `BRM` | `els_2002` (`n = 15,244`, `J = 361`) | `1,900` (`5` cells) | `12` pp (`1,107`) | **YES** | **`0E / 3W` (`CLEAN`)** (`sonnet --text-mode`)\* | **`0E / 5W` (`CLEAN`)** | **`6.343` (PASS)** | **Yes** | `$3.5396` |
| **`B5`**\*\* | **Complex Survey Design & Replicate Variance:** *Delete-a-Group Jackknife vs. Taylor Linearization Sandwich SEs under Stratification & Informative Weights* | `STATISTICS_IN_MEDICINE` | `ESS_Round_6_2012` (`n = 53,803`, `J = 29`) | `1,900` (`4` cells) | `14` pp (`1,348`) | **YES** | **`0E / 2W` (`CLEAN`)** (`sonnet --text-mode`)\* | **`0E / 5W` (`CLEAN`)** | **`6.314` (PASS)** | **Yes** | `$4.2193` |
| **`B6`**\*\* | **Intensive Longitudinal / Dynamic EMA:** *Person-Mean-Centered Multilevel AR(1), Nickell-Corrected Lag, and Pooled AR in Short-T EMA Panels* | `MBR` | `Leiden_COVID19_EMA` (`n = 3,627`, `J = 79`) | `1,900` (`5` cells) | `12` pp (`4,475`) | **YES** | **`0E / 1W` (`CLEAN`)** (`sonnet --text-mode`)\* | **`0E / 2W` (`CLEAN`)** | **`6.929` (PASS)** | **Yes** | `$3.0361` |
| **Suite** | **6 Subfields / 6 Quantitative-Methods Venues** | **6 Venues** | **4 Education + 2 Non-Ed Transfer** | **`1,900` / cell** | **`11–14` pp (`15,253` macros)** | **`6/6` (100%)** | **`6/6` (100%) `0E CLEAN`** | **`5/6` (83.3%) `0E CLEAN` (median `0.0E`)** | **`6/6` (100%) PASS (median `6.400`)** | **`5/6` Admitted** | **`$18.1429`** |

*\*At `01:00 UTC` after `B1` completed, `DEEPSEEK_API_KEY` exhausted its prepaid account balance (`HTTP 402 - Insufficient Balance`). With owner authorization, remaining regeneration and extracted-PDF-text verification passes switched to Anthropic `claude-sonnet-5-5` (`runs/v8_qmars_claude_sonnet.yaml` and `scripts/v7_falsifier_check.py --provider anthropic --text-mode --output-name v7_posthoc_falsifier_sonnet_text.json`), honestly recording `"provider": "anthropic", "model": "claude-sonnet-5-5", "mode": "extracted_pdf_text"` without spoofing provider labels.*
*\*\*Non-education domain-transfer cells (`is_non_education_transfer: true`).*

### 3.2 Cryptographic Preregistration Provenance & 7-D Dimension Medians

Every benchmark run verified `verify_frozen(protocol, protocol_sha256) == True` before and after simulation execution and before Scientific KG v2 admission:

| Cell | `gap_memo_sha256` (Approved `GapMemo`) | `protocol_sha256` (Frozen ADEMP Protocol) |
| :---: | :--- | :--- |
| **`B1`** | `42e7dde310719580402683aef5197c473e30d791fa52a9c6cfc0023aa9159a2a` | `cc66e926753d797f89a7db3e882502c76b5e17acfde9bfcc4ea2da7594545047` |
| **`B2`** | `b1e45d08e880498aaea552d38a421746dad203d90ed96e99f160ea3408b8fbf8` | `ff613eab2a5e4a8d86cc3795e00200755e499d4bce9948d4a893cbdb270254fd` |
| **`B3`** | `250537ad8bbae69c1acb444977fba8e66468b7248d4628ac3e85a3fc8f45a09f` | `f462f1bbec9b3376273f728678ab4fac83d8b69c6b5c118cfe5964274132b01a` |
| **`B4`** | `17aca76b9e9bbad59d8aca48b1d76eaa85856e878e80b013ea984284cdc2d9b5` | `0fe4213f3a9c2f09b361805bd35ae0b7725faaa223f881c4ca5067347341b1bd` |
| **`B5`** | `de6fac013a702fee15ef6acba7d0a41cfb2c38d2a35b4dce040573902220593c` | `c32f6ea7681df743829b8404b98ca50f277a0c58c659c0a6d41b0064ad34d431` |
| **`B6`** | `0733378da973d4323a903616fcf3b26fd57e351397f7fafbb745ccfe6efbf426` | `05e3be5d9f3218d01f0bb51daeed5e08d337ab1e680a716a81413006168713b6` |

**Per-Dimension 3-Review `claude-sonnet-5-5` Medians across `B1..B6` (All 42 cell-dimension medians `>= 4.50` floor):**

| Cell (`Venue`) | Dim 1: Estimand | Dim 2: ADEMP/MCSE | Dim 3: Neutrality | Dim 4: Math/Algo | Dim 5: Emp. Honesty | Dim 6: Guidance | Dim 7: Provenance | Overall Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1` (`PSYCHOMETRIKA`)** | `6.8` | `6.6` | `6.6` | `4.6` | `5.2` | `6.6` | `7.2` | **`6.286`** |
| **`B2` (`JEBS`)** | `6.6` | `6.2` | `6.2` | `5.2` | `6.8` | `7.0` | `7.4` | **`6.457`** |
| **`B3` (`PSYCHOLOGICAL_METHODS`)** | `6.6` | `6.8` | `6.9` | `5.6` | `5.9` | `7.2` | `7.3` | **`6.629`** |
| **`B4` (`BRM`)** | `6.6` | `6.2` | `6.9` | `5.6` | `6.0` | `6.2` | `7.2` | **`6.343`** |
| **`B5` (`STATISTICS_IN_MEDICINE`)** | `6.3` | `6.4` | `6.2` | `5.3` | `6.2` | `6.4` | `7.2` | **`6.314`** |
| **`B6` (`MBR`)** | `7.3` | `7.0` | `6.4` | `5.6` | `7.4` | `7.0` | `7.8` | **`6.929`** |

### 3.3 Domain Transfer & Empirical Pipeline Backward Compatibility

1. **Cross-Domain Non-Education Transfer (`B5` & `B6`):**
   - **`B5` (Biostatistics / Survey Statistics — *Statistics in Medicine*):** Evaluated unweighted OLS, design-weighted Horvitz-Thompson/Hajek WLS with Taylor linearization sandwich SEs, Pfeffermann weight-trimmed WLS, and delete-a-group jackknife variance estimation across PSU counts, stratification, and informative sampling weights, paired with a cross-national real-data illustration on **European Social Survey Round 6 (`ESS_Round_6_2012`)** (`n = 53,803` analytic respondents across `29` countries; raw `N = 54,673`). Achieved **`0E / 2W`** text-mode, **`0E / 5W`** native-PDF, and **`6.314`** on the 7-D Methods Gate.
   - **`B6` (Psychological Intensive Longitudinal Modeling — *Multivariate Behavioral Research*):** Evaluated person-mean-centered multilevel AR(1) dynamic structural models, Nickell-bias-corrected within-person lag estimators, and pooled uncentered autoregressive regression in short-$T$ panels with intermittent missing beeps, paired with a real-data ecological momentary assessment illustration on **`Leiden_COVID19_EMA`** (`n = 3,627` valid lagged beep transitions across `79` university students; raw `N = 4,372`). Achieved **`0E / 1W`** text-mode, **`0E / 2W`** native-PDF, and **`6.929`** (highest score in the suite) on the 7-D Methods Gate.
2. **First-Class V7 Empirical CLI Backward Compatibility:**
   - Verified via `.venv/bin/python -m qmars empirical --config runs/v7_deepseek_default.yaml --dataset hsls09_public --output-dir output/v8_m5_empirical_compat_smoke --dry-run` (`exit code 0`, `81` skills loaded, all V7 orchestrator invariants intact).

### 3.4 Routing Profiles, DeepSeek Telemetry & Cost Breakdown

QMARS `v8.0.0` ships two drop-in routing profiles under `runs/`:
1. **`runs/v8_qmars_deepseek_haiku.yaml` (Default Hybrid Cost-Optimized Profile, `~$1.05–$1.51 / study`):**
   - Routes high-volume drafting, gap synthesis, protocol drafting, vision display audits, and Step `(d3)` repair loops through `deepseek-flash`, structured critique/codegen/micro-falsifier stages through `claude-haiku-5-5`, and reserves `claude-sonnet-5-5` strictly for `--certify-sonnet` final certification (`B1` completed end-to-end in a single pass for **`$1.5091`**, including both independent post-hoc falsifiers and the 3-review Sonnet 7-D Methods Gate).
   - *Why DeepSeek credits consumed rapidly during `B1..B6` batch runs:* Although `deepseek-flash` input tokens are inexpensive (`$0.15 / 1M`), 12-to-14-page LaTeX manuscript drafting (`manuscript_writer`, `32k` ceiling), multi-pass `pdf_falsifier_loop` shadow-index audits over full extracted PDFs, and 6-cell discovery/protocol synthesis generate substantial uncached output and full-manuscript contexts—consuming `$2.89` across the initial 6-cell sweep and hitting the remaining prepaid DeepSeek balance (`HTTP 402`) at `01:00 UTC`.
2. **`runs/v8_qmars_claude_sonnet.yaml` (100% Anthropic Claude 5.5 Continuity Profile, `$0` DeepSeek required):**
   - Routes drafting, codegen, and PDF repair through `claude-sonnet-5-5 (effort: low)` and structured helper stages through `claude-haiku-5-5`, with automatic `HTTP 402` fail-over in `src/research/llm_router.py`.
   - Across the entire V8 effort — including M4's 24-review Sonnet anchor calibration (`$1.8444`) and M5's 6-domain benchmark plus iterative hardening reruns (`$18.1429`: `$15.2574` Anthropic + `$2.8855` DeepSeek) — total combined spend was **`$19.9873`** (`$17.1018` total Anthropic spend vs. `$68.50` available Claude budget).

---

## 4. Key M5 Methodological & Epistemic Hardening Discoveries

Running six distinct quantitative-methods subfields end-to-end surfaced five general pipeline invariants that were fixed deterministically in core QMARS modules:

1. **Priority-Sorted `\val{}` Macro Emission (`src/research/phase2_orchestrator.py`):**
   - High-dimensional factorial studies (`B3`, `B6`) can generate `>3,500` pairwise contrast combinations. Sorting `numbers.tex` macro keys so `data_report.*` -> `results.simulation_cells.*` -> `results.empirical_illustration.*` -> `results.simulation_summary.*` emit ahead of `results.named_contrasts.*` guarantees primary cell and empirical macros are never displaced.
2. **In-Adapter `rewrite_contract` Lock Verification for Step `(d3)` (`src/research/methodology_display_first.py`):**
   - Checking `⟦i⟧` placeholder exact-count invariance, bare digits inside alphanumeric variable names (`Y1`, `C0`), prohibited causal verbs (`effect of`), unchanged spans, and meta-commentary prefixes inside the Step `(d3)` adapter before returning to `repair_span_with_locks` substantially increased surgical PDF repair acceptance without compile rollbacks.
3. **Morris Binomial Coverage MCSE & Unseen-Cluster Conformal Empirical Evaluation (`src/research/sim_primitives.py`, `src/research/empirical_illustration.py`):**
   - Standardized `compute_conformal_cell_metrics_with_mcse()` on the Morris et al. (2019) binomial MCSE $\sqrt{\hat{c}(1-\hat{c})/R}$ (matching ADEMP sample-size derivation and sub-half-milli 4-decimal formatting in `_format_numbers_tex`) and upgraded `empirical_illustration.py` to evaluate held-out unseen-cluster conformal predictive coverage & interval widths directly on clustered datasets (`els_2002` in `B4`).
4. **Within-Estimand `max_arm_divergence` & Multi-Wave Reduced-Form Estimand Guidance (`src/research/empirical_illustration.py`, `src/research/phase2_orchestrator.py`):**
   - Computing `max_arm_divergence` within comparable estimand families (`_mu` vs. `_gap` rather than subtracting a subgroup gap from an overall mean in `B3`) and explicitly distinguishing single-path structural parameters from multi-wave reduced-form totals eliminated cross-section numeric contradictions.
5. **Reader-Facing Display Humanization & Cached-Section `%` Sanitization (`src/research/phase2_orchestrator.py`, `src/research/empirical_illustration.py`):**
   - Splitting concatenated compound pipeline tokens (`Person-Mean-Centered DSEM`, `Short-T High-Missingness`, `Structured Nonresponse`) with `break_long_words=False` eliminated mid-word table wrapping artifacts (`B6`), while applying `(?<!\\)(\d)%` escaping across both freshly drafted and cached `.tex` sections plus integer formatting on `empirical_raw_n` / `empirical_analytic_n` eliminated LaTeX `%` comment truncation in cached abstracts (`B5`).

---

## 5. Release Readiness & Hygiene Verification

- **All Formal `QMARS v8.0.0` Release Criteria Met (`output/v8_m5_benchmark/benchmark_summary.json`):**
  - `release_6_of_6`: **`true`** (`6/6`, 100.0%)
  - `deepseek_clean_at_least_5_of_6` (extracted-text falsifier pass): **`true`** (`6/6`, 100.0%)
  - `sonnet_clean_at_least_5_of_6` (`claude-sonnet-5-5` native-PDF pass): **`true`** (`5/6`, 83.3%)
  - `methods_gate_6_of_6` (calibrated 7-D Methods Review Gate `>= 6.20`, all dims `>= 4.50`): **`true`** (`6/6`, 100.0%, median `6.400`)
  - `domain_transfer_b5_b6_clean`: **`true`** (`B5` and `B6` both `0E` on both passes + Methods Gate `6.314` and `6.929` + KG v2 admitted)
- **Sealed & Frozen Boundaries Intact:** `0` diffs against `main` across `runs/heldout/`, `src/prose_style.py`, `src/prose_heldout_sealed.py`, `src/style_pass.py`, `src/prose_checks.py`, and `LSAR-public/config.yaml`; all V8 `data_registry/venues/*.yaml` and `data_registry/calibration/anchors_methods_v8.yaml` files strictly 7-bit ASCII; `scripts/audit_public_paths.py` clean (`0` new findings).
