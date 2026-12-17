# QMARS Version 10 (`v10.0.0`) Architecture, Closed-Loop Venue-Parity Engine & Milestone M6 Flagship Pilot Report

**Release:** `v10.0.0` (branched from `v9.0.0` @ `396c5d3` onto `v10/venue-parity-loop`)  
**Routing Stack Certified in M6:** Anthropic Claude Sonnet 5.5 (`claude-sonnet-5-5`) + Claude Haiku 5.5 (`claude-haiku-5-5`) with ephemeral prompt caching (`runs/v10_qmars_sonnet_haiku.yaml`, `runs/v10_empirical_sonnet_haiku.yaml`)  
**Venue Benchmark Corpus:** `data_registry/venue_norms_v10.yaml` (`17` venues anchored on `40` real published local journal PDFs across *Psychometrika*, *JEBS*, *MBR*, and *AERA Open*, `40` sister LSAR PDFs, and verified publisher guidelines)

---

## 1. Executive Summary

QMARS `v10.0.0` evolves the system from an *internally provenance-consistent manuscript generator* (`v8.0.0` / `v9.0.0`, where **`0/12` historical papers** passed real venue-corpus parity; mean parity score `0.60/10`) into a **Closed-Loop Venue-Parity Scientific Research & Editorial System** (`Plan -> Execute -> Venue-Native Synthesis -> Compare with Real Venue Norms + Multimodal Native-PDF Falsifier + Non-Compensatory 7-D Editorial Gate -> Upstream Stage Repair -> Re-Verify`).

Across the offline architectural milestones (`M0`–`M5`, `$0.00` API spend) and the live Milestone M6 Cycle 1 Flagship Pilot (`M_C1` on *Journal of Educational and Behavioral Statistics [JEBS]* and `E_C1` on *AERA Open*):

- **`2/2` (`100%`) V10 live flagship pilot bundles (`M_C1` and `E_C1`) passed `python -m qmars compare-venues --strict`** (`10.00/10` with `0` errors & `0` warnings on `M_C1` *JEBS*, vs. `0.00/10` in V8 `B2` & V9 `M1`; `9.65/10` with `0` errors on `E_C1` *AERA Open*, vs. `0.45/10` and `8` errors in V9 `E1`).
- **`2/2` (`100%`) V10 live flagship pilot bundles passed the upgraded Non-Compensatory 7-D Editorial Review Gates** (`6.843 >= 6.80` flagship threshold with `0` failed dimensions on `M_C1`; `6.400 >= 6.20` with `0` failed dimensions on `E_C1`, closing V9 `E1`'s `6.000 < 6.20` release leak).
- **`2/2` (`100%`) V10 live flagship pilot bundles passed `python -m qmars verify-pipeline`** with cryptographic **`paper_pdf_sha256` audit-to-PDF hash binding** across `venue_parity_report.json`, `v8_methods_review_gate.json` / `v9_empirical_review_gate.json`, and `v7_posthoc_falsifier.json` (`29` SHA-256 artifacts and `688` verified `\val{}` macros on `M_C1`; `27` SHA-256 artifacts and `162` verified `\val{}` macros on `E_C1`).
- **Multimodal `claude-sonnet-5-5` native-PDF falsification** certified **`CLEAN` (`0` errors)** across all 45 rendered APA 7 pages of `E_C1` (*AERA Open*) and drove live Cycle 1 $\rightarrow$ Cycle 2 upstream convergence on `M_C1` (*JEBS*), catching and permanently fixing 112-row appendix table page clipping (`longtable` pagination), Figure 1 vs. Table 1 cross-factor `focal_dgp_order` alignment, and empty LLM float stubs (`0` visual/table errors in Cycle 2).

---

## 2. Offline Architectural Milestones (`M0`–`M5`, `$0.00` API Spend)

| Milestone | Key Modules Added / Upgraded | Core Architectural Capabilities Delivered | Offline Verification |
| :--- | :--- | :--- | :--- |
| **`M0` — Venue-Corpus Norms & `VenueParityComparator`** | `scripts/mine_venue_norms_v10.py`, `data_registry/venue_norms_v10.yaml`, `src/research/venue_parity.py` | Empirical P10/P25/Median/P75 distributions across 17 target venues (`body_words`, `abstract_words_max`, `refs`, `ref_age`, `display_equations`, `tables`, `figures`, `factorial_cells_min`) and `$0` deterministic `VenueParityComparator` with `stage_owner` upstream routing. | `tests/test_v10_m0_venue_parity.py` |
| **`M1` — Tier-1 Dataset Contracts, Clinical Benchmarks & CRAN Parity** | `data_registry/datasets/*.yaml`, `scripts/prepare_v10_clinical_benchmarks.py`, `src/research/reference_packages.py`, `Dockerfile.sandbox_r4` | Onboarded public clinical/biostatistical benchmarks (`nhanes_clinical_survey`, `pbc_clinical_trial`, `colon_clinical_trial`), 7 pure-ASCII dataset contracts (`timss_2023`, `project_star`, `leiden_covid19_ema`, `ess_round_6_2012`, clinical datasets), hard venue-domain compatibility guards, and 5 live CRAN adapters (`survey`, `lme4`, `clubSandwich`, `mice`, `lavaan`/`semTools`). | `tests/test_v10_m1_datasets_and_cran_adapters.py` |
| **`M2` — Two-Tier Canonical + Contemporary Bibliography Engine** | `data_registry/canonical_method_citations.yaml`, `src/research/canonical_bibliography.py`, `src/research/live_scan.py`, `qmars/research_loop.py` | 65-work pure-ASCII foundational method & domain-theory citation KB (`1946–2024`), un-windowed `[1975, 2026]` discovery, full-pool Tier-1 + Tier-2 merging (`38–89` verified BibTeX works), 100% key sync with `literature_context.json`, and upstream citation propagation into `spawn-methods`. | `tests/test_v10_m2_two_tier_bibliography.py` |
| **`M3` — Crossed Factorial Engine, Hard Execution Oracles & Barnard-Rubin MI** | `src/research/protocol.py`, `src/research/sanity_oracle.py`, `src/empirical_causal_designs.py`, `src/findings_memory.py` | `12–36` cell crossed factorial protocol builder, canonical `display_short_label`/`display_full_label` resolution, `DGP_TARGET_NOT_REALIZED` / `COLLAPSED_CROSSOVER_GRID` / `PAIRWISE_DUPLICATE_ARM_BUG` / `DISPLAY_METADATA_TABLE_DESYNC` execution oracles, strict `R == R_frozen` confirmatory gate, and pre-deletion `M = 5` Barnard-Rubin covariate MI + sensitivity battery (`execute_declared_empirical_sensitivities`). | `tests/test_v10_m3_factorial_oracle_and_sensitivities.py` |
| **`M4` — Venue-Native Manuscript Architecture, Math-AST Shield, Zoomed Visuals & `replication_package/`** | `src/latex_repair.py`, `src/research/phase2_orchestrator.py`, `src/research/archetypes.py`, `src/numbers.py`, `qmars/replication_export.py`, `templates/paper_template_{quant_journal,research_note}.tex` | Character-scanner math-AST underscore shield (`0` `\_` inside math environments), 6-section venue architecture with dedicated mathematical theory section (`6–15` numbered equations), adaptive zoomed coverage axes, multi-page `longtable` full-grid appendix wiring, unified `QMARS` frontmatter attribution, 5-page `E3` research-note compiler, and standalone `replication_package/` + tested `practitioner_vignette.py`. | `tests/test_v10_m4_manuscript_math_visuals_and_vignette.py` |
| **`M5` — Closed-Loop CLI (`compare-venues`, `run-loop`), Non-Compensatory Vetoes & PDF SHA-256 Binding** | `qmars/venue_loop.py`, `qmars/cli.py`, `qmars/provenance_dag.py`, `src/research/{methods,empirical}_review_gate.py`, `scripts/v7_falsifier_check.py` | Non-compensatory desk-reject vetoes (`overall_median <= 4.0`, in-place `run_status.json["released"] = False` blocking), `paper_pdf_sha256` cryptographic binding verified fail-closed by `qmars verify-pipeline`, and `qmars compare-venues` / `qmars run-loop` CLI subcommands. | `tests/test_v10_m5_closed_loop_and_pdf_binding.py` |

---

## 3. Live Milestone M6 Cycle 1 Flagship Pilot Scorecard (`V8` vs. `V9` vs. `V10` vs. Real Journals)

| Study ID | Track & Target Venue | Body Words (Obs / Real Med) | Abstract (Obs / Cap) | Cited Refs (Obs / Real Med) | Display Eqs (`0` math `\_`) | Experimental / Sensitivity Depth | `qmars compare-venues --strict` | Non-Compensatory 7-D Gate | Native-PDF `claude-sonnet-5-5` | `qmars verify-pipeline` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **V8 `B2`** *(baseline)* | Methodology (`JEBS`, `Project_STAR`) | `3,840` / `8,377` | `206` / `200` | `9` / `38.5` | `1` | `6` OFAT cells (`R=1,900`), `0` replication pkg | `0.00/10` (**FAIL**, `11` err) | `6.70` *(compensatory)* | Not run | Pre-V9 |
| **V9 `M1`** *(baseline)* | Methodology (`JEBS`, `Project_STAR`) | `4,315` / `8,377` | `354` / `200` | `9` / `38.5` | `2` | `5` OFAT cells (`R=1,900`), `1` orphan table, `0` pkg | `0.00/10` (**FAIL**, `14` err) | `6.586` *(compensatory)* | `1` err, `5` warn | `PASS` *(no PDF hash lock)* |
| **V10 `M_C1`** | **Methodology (`JEBS`, `Project_STAR`)** | **`7,753` / `8,377`** *(> P25 `7,454`)* | **`199` / `200`** | **`38` / `38.5`** *(`60` in `.bib`)* | **`15` (`0` `\_`)** | **`28` crossed factorial cells ($3\times 3\times 3+1$) $\times 4$ arms = `112` cells (`R=1,900`), 4p `longtable` App. A1, runnable `replication_package/`** | **`10.00/10` (PASS, `0` err, `0` warn)** | **`6.843` (PASS, `0` failed dims)** | **`0` visual/table err** (`2` Discussion RMSE-tie prose items) | **`PASS` (`29` artifacts, `688` macros, PDF SHA-256 bound)** |
| **V9 `E1`** *(baseline)* | Empirical (`AERA_OPEN`, `hsls09_public`) | `5,432` / `11,410` | `176` / `150` | `25` / `66.5` | `0` | Single `IterativeImputer`, confessed unexecuted sensitivities, fragility self-contradiction | `0.45/10` (**FAIL**, `8` err) | `6.000` (**FAIL `< 6.20`**) | `CLEAN` (`0` err, `1` warn) | `PASS` *(no PDF hash lock)* |
| **V10 `E_C1`** | **Empirical (`AERA_OPEN`, `hsls09_public`)** | **`8,476` / `11,410`** *(>= `8,000` min)* | **`111` / `150`** | **`57` / `66.5`** *(> P25 `54.2`, `89` in `.bib`)* | **`3` (`0` `\_`)** | **`M1–M5` causal SOO + `M=5` Barnard-Rubin MI (`13,925` obs, `12,731` imputed cells, `+0.0335`) + Trimmed AIPW (`+0.0321`) in App. Table A1 + `replication_package/`** | **`9.65/10` (PASS, `0` err, `1` P25 note)** | **`6.400` (PASS, `0` failed dims)** | **`CLEAN` (`0` err, `2` warn)** | **`PASS` (`27` artifacts, `162` macros, PDF SHA-256 bound)** |

---

## 4. Reproducibility & Verification Commands

```bash
# 1. Offline cryptographic + PDF-hash verification on V10 Cycle 1 Flagship Bundles ($0 API spend)
python -m qmars verify-pipeline --run-dir output/v10_m6_cycle1_pilot/m_c1_jebs/candidates/candidate_01_estimand_matched_site_fe_reml_mundlak_aipw_ics
python -m qmars verify-pipeline --run-dir output/v10_m6_cycle1_pilot/e_c1_aera_open

# 2. Offline strict Venue-Corpus Parity verification ($0 API spend)
python -m qmars compare-venues \
  --run-dir output/v10_m6_cycle1_pilot/m_c1_jebs/candidates/candidate_01_estimand_matched_site_fe_reml_mundlak_aipw_ics \
  --run-dir output/v10_m6_cycle1_pilot/e_c1_aera_open \
  --strict

# 3. Standalone open-science practitioner vignettes ($0 API spend)
python output/v10_m6_cycle1_pilot/m_c1_jebs/candidates/candidate_01_estimand_matched_site_fe_reml_mundlak_aipw_ics/replication_package/practitioner_vignette.py
python output/v10_m6_cycle1_pilot/e_c1_aera_open/replication_package/practitioner_vignette.py

# 4. Full offline regression, self-test, lint, 7-bit ASCII, sealed-file & public-path gates ($0 API spend)
pytest -q tests/test_v10_*.py tests/test_v9_*.py tests/test_v8_*.py tests/test_venues.py tests/test_latex_repair.py
python -m src.host_selftest
ruff check qmars/ src/research/venue_parity.py src/research/canonical_bibliography.py src/research/sanity_oracle.py src/research/empirical_review_gate.py src/research/methods_review_gate.py src/research/archetypes.py src/empirical_causal_designs.py tests/test_v10_*.py
python scripts/audit_public_paths.py
```
