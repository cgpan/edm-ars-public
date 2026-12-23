# QMARS Version 12 (`v12.0.0`) Meta-Analysis & Quantitative Research Synthesis Architecture, Post-Audit Remediation, and External Blind QMAR `v2.0.0` Gatekeeper Report

- **System:** `QMARS` (*Quantitative Methods Automated Research System*, `v12.0.0`, Unified Kernel `12.0.0`)
- **Branch:** `v12/meta-analysis-synthesis`
- **External Blind Gatekeeper:** `QMAR` (*Quantitative Methods Auto-Reviewer*, `v2.0.0`, sealed at commit `0aa5dbc` on branch `v2/qmar-strict-gatekeeper`)
- **Live Subscription-CLI Backend:** `CLAUDE_BACKEND=cli` via `src/claude_cli_backend.py` (`claude -p`, `claude-sonnet-5-6` + `claude-haiku-5-5`, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`, profile `runs/v12_qmars_claude_cli_sonnet_haiku.yaml`)
- **Total Billed API Spend:** **`$0.0000`** (`0` paid API tokens billed across all `M0`--`M6` offline builds, 3-engine CRAN R synthesis suites, `SymPy` symbolic proofs, `PyMuPDF` vector visual geometry audits, flagship syntheses, post-audit remediations, and external blind QMAR `v2.0.0` 3-referee evaluations).

---

## 1. Architectural Upgrades in QMARS `v12.0.0` (`M0`--`M6` + Post-Audit Engine Remediations)

QMARS `v12.0.0` adds first-class, publication-grade **Meta-Analysis & Quantitative Research Synthesis** capabilities across **Mode A — Substantive Research Synthesis (`--track meta_analysis`)** and **Mode B — Methodological Meta-Analysis Simulation & Benchmarking (`--track methodology`)**, paired with a sealed external black-box subprocess gatekeeper (**QMAR `v2.0.0`**):

1. **`M0` — Deterministic CRAN Meta-Analysis Environment & Dual Zero-Hallucination Input Regimes (`r_versions.json`, `Dockerfile.sandbox_r4`, `r_helpers/export_metadat_corpus.R`, `data_registry/datasets/meta_*.yaml`, `src/meta_onboard.py`, `src/meta_pdf_extractor.py`):**
   - **Pure-CRAN Environment (Zero `OpenMx`/JAGS/Stan):** Integrates `metafor` (`5.2.1`), `metadat` (`1.6.0`), `clubSandwich` (`0.7.1`), `lavaan` (`0.7.3`), `netmeta` (`2.9.0`), and `weightr` (`2.0.2`) for deterministic Apple Silicon and Linux Docker builds.
   - **Input Regime A (Curated Coded Effect-Size & Correlation Tables):** Registers 7 Tier-1 meta-analysis contracts (`meta_konstantopoulos2011`, `meta_bangertdrowns2004`, `meta_assink2016`, `meta_bcg_clinical`, `meta_craft2003_masem`, `meta_becker2007_masem`, `meta_hasselblad1998_nma`) plus `python -m qmars onboard --meta-table <csv/xlsx>`.
   - **Input Regime B (PRISMA 2020 Screening & Full-Text PDF Extraction):** `src/meta_pdf_extractor.py` enforces strict integer conservation in `prisma_flow.json` and dual-pass full-text PDF extraction writing `{pdf_sha256, page, table_or_verbatim_quote, raw_stats, computed_es}` to `extraction_audit.json`, gated by `python -m qmars confirm-coding`.
2. **`M1` — Certified Effect-Size Calculus, Polarity Guard & 3-Engine CRAN Synthesis Suite (`src/meta_effect_calculus.py`, `r_helpers/meta_analysis_engine.R`, `src/meta_analysis_engine.py`, `r_helpers/cran_batch_estimators.R`):**
   - **Effect-Size Calculus & Polarity Guard:** Exact Python + `metafor::escalc` parity (`< 1e-8`) across Cohen's $d$, Hedges' unbiased $g$ ($J(\text{df})$), pre-post $d_{\text{ppc2}}$, Hedges (2007) cluster-RCT ICC design-effect variance adjustment, Fisher's $z \leftrightarrow r$, $\ln \text{OR}$, $\ln \text{RR}$, $\text{RD}$, $\ln \text{HR}$, and mandatory `OutcomePolarityHarmonizer`.
   - **Engine 1 — Pairwise Univariate HKSJ & 3-Level CHE + `clubSandwich` CR2 RVE (Pustejovsky & Tipton 2022):**
     - Imputes block-diagonal sampling covariance $\mathbf{V}(\rho)$ (`\rho = 0.60` default + mandatory sweep `\rho \in \{0.0, 0.2, 0.4, 0.6, 0.8\}` alongside explicit `\rho = 0` `baseline_3level_reml` benchmark), fits `metafor::rma.mv(yi, V, random = ~ 1 | study_id / es_id)`, and computes `clubSandwich` `CR2` Satterthwaite SEs/CIs, profile-likelihood CIs for `\hat{\tau}, \hat{\omega}`, Cheung multilevel `I^2`, and **95% Prediction Intervals**.
     - **Post-Audit Remediations in `r_helpers/meta_analysis_engine.R`:**
       1. *Simplex-Constrained Convex CHE Study Composites:* Projects within-study CHE covariance $\mathbf{V}_{k,\mathrm{CHE}} = \mathbf{S}_k(\rho) + \hat{\omega}^2\mathbf{I}_{m_k}$ onto the probability simplex ($\mathbf{w}_k^{\star} \ge \mathbf{0}, \mathbf{1}^{\top}\mathbf{w}_k^{\star} = 1$) with consistent marginal within-study composite variance $v_k^{\star} = \mathbf{w}_k^{\star\top}\mathbf{V}_{k,\mathrm{CHE}}\mathbf{w}_k^{\star}$ across single- and multi-contrast studies, preventing negative pure-sampling GLS control-variate extrapolation.
       2. *Single-Cluster ($K = 1$) Moderator Isolation & $2 \times 2$ ($\rho \times \text{inference}$) Attribution:* Automatically isolates moderator levels residing in a single study ($K = 1$, zero between-study replication) into `single_cluster_levels` descriptive summaries without degenerate `CR2` $p$-values, sets the largest-$K$ category as reference, emits Mundlak within- vs. between-study contextual decompositions, and reports the full $2 \times 2$ (`\rho = 0` vs. `\rho_default` $\times$ model-based $t_{M-p}$ vs. `CR2` `HTZ`) F/p matrix.
       3. *Upgraded 4-Method Publication-Bias Battery:* Pairs `CR2` Egger and `CR2` `PET-PEESE` with $B = 400$ study-cluster-bootstrapped Vevea--Hedges `3PSM` intervals and dual Mathur--VanderWeele selection-ratio sensitivity curves reporting both CHE-anchored (`s_value_ci`) and marginal-outcome (`s_value_ci_marginal_weights`) thresholds across $\eta \in \{1, 1.5, 2, 3, 5, 10, 20\}$.
   - **Engine 2 — Two-Stage Meta-Analytic SEM (TSSEM / MASEM via Native `metafor::rcalc` + `lavaan` WLS).**
   - **Engine 3 — Frequentist Graph-Theoretical Network Meta-Analysis (`CRAN::netmeta`).**
3. **`M2` & `M3` — Tamper-Evident Provenance Lock, `SymPy` Proofs, Synthesis Displays & `SIM_METRIC` / `SIM_MCSE` Precision (`qmars/meta_analysis.py`, `src/meta_displays.py`, `src/numbers.py`, `src/name_labels.py`):**
   - `src/meta_displays.py` renders honest **Curated Synthesis Corpus Data-Provenance Diagrams** (`meta_fig1_prisma.pdf`) when `input_regime != "regime_b_prisma_pdf"` (never fabricating database screening counts), convex CHE study-level forest plots with outer **95% PI whiskers** (`meta_fig2_forest.pdf`), study-architecture audit tables (`meta_tab5_studies.tex`), and formatted $p$-values (`< .001` rather than `.000`).
   - `src/numbers.py` & `src/name_labels.py` add 3-decimal `SIM_METRIC` and 4-decimal `SIM_MCSE` semantic types for all ADEMP simulation blocks (`arm_metrics.`, `sensitivity_and_fallback_metrics.`, `protocol_contrasts.`, `paired_contrasts.`, `simulation_cells.`, `extension_metrics.`, `best_arm_contrasts.`) so macro rounding never creates false 3-decimal vs. 2-decimal ties, while speeding up 35,000-macro inventories from `> 4 min` to `< 3 s`.
4. **`M4` & `M5` — On-Domain 127-Work Citation Registry & Sealed External QMAR `v2.0.0` Subprocess Gate (`data_registry/canonical_method_citations.yaml`, `src/research/canonical_bibliography.py`, `qmars/env.py`, `src/review_gate.py`, `qmars/cli.py`):**
   - Expands `canonical_method_citations.yaml` to `127` 7-bit ASCII works while restricting `canonical_bibliography.py` on `meta_analysis` / synthesis runs strictly to on-domain synthesis methodology (zero cross-domain psychometric DIF/EFA/mediation citation leakage).
   - Integrates **QMAR `v2.0.0`** (`QMAR_HOME` -> `QMARS_LSAR_HOME` -> `LSAR_HOME` resolution in `qmars/env.py`) strictly as an external, sealed black-box subprocess evaluator (`python -m qmars gate-review --run-dir ... --venue ... --track ... --samples 3`), keeping `qmar_calibrated: true` / `lsar_calibrated: true` restricted solely to empirically two-sided MFRM-calibrated venues (`PSYCHOLOGICAL_BULLETIN`, `RESEARCH_SYNTHESIS_METHODS`, `REVIEW_OF_EDUCATIONAL_RESEARCH`, `PSYCHOLOGICAL_METHODS`, `JEBS`, `AERA_OPEN`).

---

## 2. Internal Deterministic Certification Matrix (`$0.0000` Billed)

Both remediated V12 flagship bundles pass every internal deterministic QMARS V12 gate (`compare-venues --strict`, `PyMuPDF` visual geometry, `SymPy` `verify-theory`, W3C PROV `verify-pipeline`, and bare `env -i` zero-dependency Python `stdlib` replication):

| # | Flagship Bundle | Mode & Target Journal | Scope & Post-Audit Upgrades | `compare-venues --strict` | `PyMuPDF` Visual Gate | Bare `env -i` `stdlib` `run_replication.py` | `SymPy` `verify-theory` & W3C `verify-pipeline` |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | `output/v12_live_cli_campaign/MA_V12_PSYCH_BULL_ASSINK/candidates/candidate_01` | **Mode A (`meta_analysis`)** / *Psychological Bulletin* (`PSYCHOLOGICAL_BULLETIN`) | `meta_assink2016` ($K = 17, M = 100$): 3-level CHE-CR2 vs. $\rho = 0$ REML, convex CHE composites ($v_k^{\star}$ including $\hat{\omega}^2$), $K=1$ covert isolation, $2 \times 2$ ($\rho \times \text{inference}$) attribution, $B=400$ cluster-boot `3PSM`, CHE-anchored (`5.20`) & marginal (`1.53`) Mathur--VanderWeele $s_{\mathrm{CI}}$ | **`10.00 / 10` (`PASS`, `0`E / `0`W, `9,209` body words)** | **`PASS` (`0`E / `0`W)** | **`PASS` (`exit 0`, pure `stdlib`)** | **`PASS` (`2/2` props) & `PASS` (`errors: []`)** |
| **2** | `output/v12_live_cli_campaign/M_V12_RSM_BENCHMARK/candidates/candidate_01_che_rve_3level_3psm_petpeese_12cell_benchmark` | **Mode B (`methodology`)** / *Research Synthesis Methods* (`RESEARCH_SYNTHESIS_METHODS`) | `40`-cell crossed factorial benchmark ($R = 1,900$) across 5 locked arms (`CHE-CR2`, `3-Level`, `3PSM-Naive`, `WLS PET-PEESE-CR2`, `3PSM-CR`) + full-grid `4PSM-CR` ($p=.025, .05$) & `CHE-PET-PEESE-CR2`, $K=15$ `3PSM-Boot`, $K=25$ / $\omega>\tau$ / omnibus / off-menu $p<.10$ / smooth-logistic cells, CRAN parity across 8 analytical estimators (`< 2e-6`), and $2 \times 2$ (`WLS/CHE` $\times$ `PET/PEESE`) 11-district school-calendar LOO audit | **`10.00 / 10` (`PASS`, `0`E / `0`W, `7,822` body words)** | **`PASS` (`0`E / `0`W, `max_x = 544.4pt`)** | **`PASS` (`exit 0`, pure `stdlib`)** | **`PASS` (`3/3` props + `verify_theory.py`) & `PASS` (`errors: []`)** |

---

## 3. Honest External Blind Evaluation Under Sealed QMAR `v2.0.0` (`0aa5dbc`, `$0.00` Billed)

To prevent generator--judge Goodharting, both flagship bundles were evaluated blindly under the **completely frozen external QMAR `v2.0.0` 5-gate evaluator** (`--samples 3`, `claude-sonnet-5-6` over subscription CLI, `$0.00` billed, verified via `python -m qmar verify-gate -> valid: true, errors: []`) both **before** and **after** V12 post-audit remediation:

| Flagship & Target Venue | Evaluation Phase | Gate 1 Forensics (`env -i` Replic. + Stats + Refs) | MFRM Posterior $\theta$ (`90% LB` vs. Venue $\tau_v$) | Consensus `FATAL` Defects | Referee Verdicts (`3` Blind Draws) | Key Dimension Medians (`Pre -> Post`) | Sealed QMAR `v2.0.0` Gate Verdict & Honest Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`MA_V12_PSYCH_BULL_ASSINK`** (*Psychological Bulletin*, `meta_analysis`) | **Pre-Remediation** | `HARD_FAIL` (`REPLICATION_EXECUTION_FAILED`) | `5.041` (`4.823 < 5.483`) | `3` `FATAL` | `0 A / 0 mR / 0 MR / 3 DR` (`5.06 / 10`) | `Dep/CR2: 6.00`, `Bias/PI: 6.00`, `Cite: 4.80`, `Necessity: 3.20` | **`FAIL (HARD_FAIL_FORENSICS + VETOED_EDITORIAL / DESK_REJECT)`** |
| **`MA_V12_PSYCH_BULL_ASSINK`** (*Psychological Bulletin*, `meta_analysis`) | **Post-Remediation** | **`CLEAN` (`0` hard fails)** | `5.463` (`5.187 < 5.483`) | `0` consensus (`1` draw `PEDAGOGICAL_SUBSET`) | `0 A / 0 mR / 2 MR / 1 DR` (**`5.55 / 10`**, `+0.49`) | **`Dep/CR2: 7.80` (`+1.80`)**, **`Cite: 6.00` (`+1.20`)**, `Bias/PI: 6.00`, `ES Calc: 5.50`, `PRISMA: 5.00`, `Necessity: 4.00` | **`FAIL (VETOED_EDITORIAL / MAJOR_REVISION)`** — Statistical modeling scored **`7.80 / 10`**, but QMAR rightfully vetoes publishing a secondary reanalysis of an anonymized 17-study `CRAN::metadat` teaching subset (`dat.assink2016`, collapsed binary disorder code, no primary-study identities) in *Psychological Bulletin* where a 20-study disaggregated domain review (`Wibbelink et al., 2017`) already exists. |
| **`M_V12_RSM_BENCHMARK`** (*Research Synthesis Methods*, `methodology`) | **Pre-Remediation** | `HARD_FAIL` (`REPLICATION_EXECUTION_FAILED`) | `5.512` (`5.269 > 5.077`) | `1` `FATAL` (`PROSE_DISPLAY_CONTRADICTION`) | `0 A / 0 mR / 3 MR / 0 DR` (`5.48 / 10`) | `Math: 6.50`, `Cite: 6.20`, `Necessity: 6.00`, `Emp: 6.00`, `ADEMP: 5.50`, `Neutrality: 5.50`, `Clarity: 4.20` | **`FAIL (HARD_FAIL_FORENSICS + VETOED_EDITORIAL / MAJOR_REVISION)`** |
| **`M_V12_RSM_BENCHMARK`** (*Research Synthesis Methods*, `methodology`) | **Post-Remediation** | **`CLEAN` (`0` hard fails)** | **`6.383` (`6.197 >> 5.077`, `P(>tau)=1.000`, `clears_cutoff: true`)** | **`0` `FATAL` (`[]`)** | `0 A / 0 mR / 3 MR / 0 DR` (**`6.43 / 10`**, `+0.95`; peak `6.53`) | **`Necessity: 7.00` (`+1.00`)**, **`Math: 7.00` (`+0.50`)**, **`Cite: 7.00` (`+0.80`)**, **`Emp: 7.00` (`+1.00`)**, **`ADEMP: 6.50` (`+1.00`)**, `Neutrality: 6.30` (`+0.80`), `Clarity: 4.50` | **`FAIL (VETOED_EDITORIAL / MAJOR_REVISION)`** — Clears Gate 1 (`CLEAN`), Gate 2, Gate 5 MFRM cutoff by `+1.12` points (`6.197 > 5.077`), and **`5 / 8` non-compensatory `6.50` floors (`4` dims at `7.00`)** with **`0` desk rejects and `0` fatal defects**; held at `MAJOR_REVISION` strictly on manuscript+appendix length (`~22.7k` total PDF tokens vs. `7k-12k` RSM norm) and post-lock `All-Comp. Leader` tie/prose reconciliation. |

### Key Substantive, Methodological & Architectural Takeaways Verified by QMAR `v2.0.0`

1. **Why Non-Compensatory Gatekeeping Matters (Closing the Internal `7.80 / 10` Loophole):**
   - Under QMARS's internal V12 7-D compensated-mean review gate, `MA_V12_PSYCH_BULL_ASSINK` scored `7.80 / 10` (`PASS`) because strong statistical execution (`CHE-CR2`, `CR2` Satterthwaite $df$, 95% PI) averaged out the structural limitation of using a packaged tutorial dataset (`dat.assink2016`). External QMAR `v2.0.0` cleanly separates those two facets: it rewards the remediated statistical synthesis with **`7.80 / 10`** on *Dependence Modeling & Small-Sample Inference*, while enforcing a non-compensatory floor on *Substantive Necessity* (`4.00 < 6.50`) so tutorial table reanalyses cannot be passed off as flagship *Psychological Bulletin* reviews. For flagship substantive synthesis venues (`PSYCHOLOGICAL_BULLETIN`, `REVIEW_OF_EDUCATIONAL_RESEARCH`), users should run **Input Regime B** (`qmars extract-effects` + `confirm-coding` on de novo PRISMA 2020 primary PDF corpora) rather than packaged teaching datasets.
2. **New Methodological Findings in the Extended `M_V12_RSM_BENCHMARK` Suite (`40` Locked Cells + Full-Grid `4PSM-CR` & `CHE-PET-PEESE-CR2` + `8` Structural Stress Cells):**
   - **Dependence vs. Single- & Multi-Cutpoint Step Selection (`CHE-CR2`, `3PSM-CR`, `4PSM-CR`):** Naive independence `3PSM` failed nominal `[0.925, 0.975]` coverage in all `40 / 40` cells (`20.3%`--`27.4%` Type I error without selection). `3PSM-CR` (cluster score sandwich + $t_{K-1}$) restored nominal calibration across matched selection at $K = 40$ (cutting severe-selection RMSE by `60%`--`68%` over `CHE-CR2`), and two-cutpoint `4PSM-CR` ($p = .025, .05$) restored shifted-threshold ($c = 1.645$) coverage at $K = 40$ (`0.917`--`0.939`), **but** suffered `40.2%`--`84.7%` depleted-bin nonconvergence under severe matched ($c = 1.960$) censoring and failed under unanticipated off-menu ($p < .10$, coverage `0.296`) or smooth logistic selection (`0.559`), where study-composite `C-Agg-CR` (`0.663`--`0.724`) and `CHE-PET-PEESE-CR2` (`0.763`--`0.765`) proved substantially more resilient.
   - **Multilevel `CHE-PET-PEESE-CR2` vs. Diagonal WLS `PET-PEESE-CR2` (`2 x 2` Unconfounded Empirical Decomposition):** Across all `40` scenarios, three-level `CHE-PET-PEESE-CR2` reduced unselected RMSE by `11.4%`--`20.5%` relative to diagonal WLS `PET-PEESE-CR2` and cut $K = 15$ low-$df$ ($df_{\mathrm{Satt}} < 4.0$) rates from `38.3%`--`44.1%` down to `9.0%`--`17.0%` (`0.0%` across all $K = 40$ scenarios). On the 11-district modified school calendar synthesis (`dat.konstantopoulos2011`, $M = 56$ schools), holding functional form fixed in a $2 \times 2$ (`WLS` vs. `CHE` $\times$ `PET` vs. `PEESE`) audit showed that switching from diagonal WLS to `CHE` weighting alone raised `PET` $df_{\mathrm{Satt}}$ from `1.68` to `6.77` (narrowing 95% CI width by `44%`, from `1.37` to `0.77`) and raised `PEESE` $df_{\mathrm{Satt}}$ from `1.55` to `8.17` (narrowing width by `58%`, from `1.24` to `0.52`, with `0 / 11` LOO deletions below $df_{\mathrm{Satt}} = 4.0$).

---

## 4. Offline Verification & Hygiene Scorecard (`$0.00`)

- **Pytest Verification Suite (`tests/test_qmar_v2_subprocess_gate.py`, `tests/test_v12_meta_analysis_suite.py`, `tests/test_numbers.py`, `tests/test_phase1f_numbers.py`, `tests/test_number_macro_names.py`, `tests/test_claude_cli_backend.py`):** All unit, numerical-formatting, remediation-guard, and external black-box QMAR `v2.0.0` subprocess tests passing.
- **Static, ASCII & Public-Path Hygiene:** `ruff check` (`0` errors), pure 7-bit ASCII across all `data_registry/**/*.yaml` manifests (`127` canonical method citations, `20` venue profiles), and `python scripts/audit_public_paths.py` (`0` findings in both `edm-ars-public` and `LSAR-public`).

---

## 5. V12 + External QMAR `v2.0.0` CLI Quick Reference (`$0.00` Subscription-CLI Commands)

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

# 2. Internal deterministic verification gates ($0.00 offline)
python -m qmars compare-venues --run-dir <candidate_dir> --strict
python -m qmars verify-theory --run-dir <candidate_dir>
python -m qmars verify-pipeline --run-dir <candidate_dir>

# 3. Sealed external black-box QMAR v2.0.0 five-gate evaluation ($0.00 subscription CLI)
QMAR_HOME=/path/to/LSAR-public python -m qmars gate-review \
  --run-dir <candidate_dir> \
  --venue RESEARCH_SYNTHESIS_METHODS \
  --track methodology \
  --samples 3
```
