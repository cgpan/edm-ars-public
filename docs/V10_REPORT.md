# QMARS Version 10 (`v10.0.0`) Architecture, Closed-Loop Venue-Parity Engine & Milestone M6 Full 8-Venue Certification Report

**Release:** `v10.0.0` (branched from `v9.0.0` @ `396c5d3` onto `v10/venue-parity-loop`)  
**Routing Stack Certified in M6:** Anthropic Claude Sonnet 5.5 (`claude-sonnet-5-5`) + Claude Haiku 5.5 (`claude-haiku-5-5`) with `R5` ephemeral prompt caching (`runs/v10_qmars_sonnet_haiku.yaml`, `runs/v10_empirical_sonnet_haiku.yaml`, `runs/v10_smr_did_sonnet_haiku.yaml`)  
**Venue Benchmark Corpus:** `data_registry/venue_norms_v10.yaml` (`17` venues anchored on `40` real published local journal PDFs across *Psychometrika*, *JEBS*, *MBR*, and *AERA Open*, `40` sister LSAR PDFs, and verified publisher guidelines)

---

## 1. Executive Summary

QMARS `v10.0.0` evolves the system from an *internally provenance-consistent manuscript generator* (`v8.0.0` / `v9.0.0`, where **`0/12` historical papers** passed real venue-corpus parity; mean parity score `0.60/10`) into a **Closed-Loop Venue-Parity Scientific Research & Editorial System** (`Plan -> Execute -> Venue-Native Synthesis -> Compare with Real Venue Norms + Multimodal Native-PDF Falsifier + Non-Compensatory 7-D Editorial Gate -> Upstream Stage Repair -> Re-Verify`).

Across the offline architectural milestones (`M0`–`M5`, `$0.00` API spend) and the complete Milestone M6 live campaign (**Cycle 1 Flagship Pilot + Cycle 2 Multi-Venue Expansion**, covering **all `8 / 8` target journals** plus the **`E3_C2` Certified Method-Transfer Brief Research Note**):

- **`8 / 8` (`100.0%`) V10 full-article flagship bundles passed `python -m qmars compare-venues --strict`** (`0` errors across all 8 target journals; **mean parity score `9.87 / 10.0`**, with perfect **`10.00 / 10.0`** scores on *JEBS*, *Statistics in Medicine*, *Sociological Methods & Research*, *Psychometrika*, and *Behavior Research Methods*, and **`9.65 / 10.0`** on *AERA Open*, *Multivariate Behavioral Research*, and *Psychological Methods*).
- **`8 / 8` (`100.0%`) V10 full-article flagship bundles passed the Non-Compensatory 7-D `claude-sonnet-5-5` Editorial Review Gates** (`0` failed dimensions, `0` hard vetoes across all 8; **mean 7-D editorial median `6.82 / 10.0`**, led by `7.329` on *MBR*, `7.129` on *BRM*, `6.957` on *Psychological Methods*, `6.857` on *Statistics in Medicine*, `6.843` on *JEBS*, `6.743` on *Psychometrika*, `6.400` on *AERA Open*, and `6.300` on *SMR*).
- **`9 / 9` (`100.0%`, including `E3_C2`) V10 live bundles passed `python -m qmars verify-pipeline`** idempotently after `compare-venues --strict`, verifying **`239` SHA-256 artifacts** and **`3,493` `\val{}` macros** with cryptographic **`paper_pdf_sha256` audit-to-PDF hash binding**.
- **Closed-Loop Bidirectional Empirical $\leftrightarrow$ Methodological Research Triangle Completed:** `E_C1` (*AERA Open*, `hsls09_public`, `n = 14,042`) spawned data-calibrated methodological flagship `M_C2_PM` (*Psychological Methods*, `G = 186, ICC = 0.112, CV = 0.45`, `56` cells at `R = 1,900`) via `qmars spawn-methods`; `M_C2_PM`'s certified `cert_cluster_crossfit_aipw` estimator was registered in `CertifiedEstimatorRegistry` and transferred back onto `E_C1` via `transfer_certified_estimator_to_empirical` to compile and verify **`E3_C2`** (`6`-page, `1,841`-word Brief Research Note PDF, upgrading V9 `E3`'s `10`-word stub).

---

## 2. Offline Architectural Milestones (`M0`–`M5`) & Cycle-1/Cycle-2 Refinements (`R1`–`R5`)

| Milestone | Key Modules Added / Upgraded | Core Architectural Capabilities Delivered | Regression Suite |
| :--- | :--- | :--- | :--- |
| **`M0` — Venue-Corpus Norms & `VenueParityComparator`** | `scripts/mine_venue_norms_v10.py`, `data_registry/venue_norms_v10.yaml`, `src/research/venue_parity.py` | Empirical P10/P25/Median/P75 distributions across 17 target venues and `$0` deterministic `VenueParityComparator` with `stage_owner` upstream routing. | `tests/test_v10_m0_venue_parity.py` |
| **`M1` — Tier-1 Dataset Contracts, Clinical Benchmarks & CRAN Parity** | `data_registry/datasets/*.yaml`, `scripts/prepare_v10_clinical_benchmarks.py`, `src/research/reference_packages.py`, `Dockerfile.sandbox_r4` | Onboarded public clinical/biostatistical benchmarks (`nhanes_clinical_survey`, `pbc_clinical_trial`, `colon_clinical_trial`), pure-ASCII dataset contracts, hard venue-domain compatibility guards, and 5 live CRAN adapters (`survey`, `lme4`, `clubSandwich`, `mice`, `lavaan`/`semTools`). | `tests/test_v10_m1_datasets_and_cran_adapters.py` |
| **`M2` — Two-Tier Canonical + Contemporary Bibliography Engine** | `data_registry/canonical_method_citations.yaml`, `src/research/canonical_bibliography.py`, `src/research/live_scan.py`, `qmars/research_loop.py` | 68-work pure-ASCII foundational method & domain-theory citation KB (`1946–2024`), un-windowed `[1975, 2026]` discovery, 3-way partitioned bibliography priority hints (`34–57` cited refs across `60–89` verified `.bib` entries), and upstream citation propagation into `spawn-methods`. | `tests/test_v10_m2_two_tier_bibliography.py` |
| **`M3` — Crossed Factorial Engine, Hard Execution Oracles & Barnard-Rubin MI** | `src/research/protocol.py`, `src/research/sanity_oracle.py`, `src/empirical_causal_designs.py`, `src/stages/v7_hooks.py` | `14–28` scenario crossed factorial protocol builder (`54–112` arm-by-DGP cells at `R = 1,900`), `PAIRWISE_DUPLICATE_ARM_BUG` / `DISPLAY_METADATA_TABLE_DESYNC` self-healing oracles, and pre-deletion `M = 5` Barnard-Rubin covariate MI + DiD cohort-composition sensitivity battery. | `tests/test_v10_m3_factorial_oracle_and_sensitivities.py` |
| **`M4` — Venue-Native Architecture, Math-AST Shield, Zoomed Visuals & `replication_package/`** | `src/latex_repair.py`, `src/research/phase2_orchestrator.py`, `src/research/archetypes.py`, `src/figure_contract.py`, `qmars/replication_export.py`, `templates/paper_template_*.tex` | Math-AST underscore shield (`0` `\_` inside math across all 9 PDFs), dedicated theory section (`3–15` numbered equations), multi-page `longtable` full-grid appendix with `%`-safe escaping, zoomed conformal axes, multi-core `ProcessPoolExecutor` DGP scaling, 6-page `E3` research-note PDF compiler, and runnable `replication_package/`. | `tests/test_v10_m4_manuscript_math_visuals_and_vignette.py` |
| **`M5` & `R1`–`R5` — Closed-Loop CLI, Non-Compensatory Vetoes, Prefix Caching & PDF Hash Binding** | `qmars/venue_loop.py`, `qmars/cli.py`, `qmars/provenance_dag.py`, `src/research/{methods,empirical}_review_gate.py`, `scripts/v7_falsifier_check.py` | Non-compensatory desk-reject vetoes, `paper_pdf_sha256` cryptographic binding, idempotent read-only `compare-venues`, `R5` cached falsifier prefix (`$0.21–$0.28`/pass) with automatic `32k` `max_tokens` retry, `QMARS` frontmatter attribution, and paired-MCSE sub-`0.003` RMSE precision rules. | `tests/test_v10_m5_closed_loop_and_pdf_binding.py`, `tests/test_v10_m6_r1_r5_refinements.py` |

---

## 3. Complete 8-Venue + `E3_C2` Live Certification Scorecard (`Cycle 1` + `Cycle 2`)

| Study ID | Target Venue (`Track`, Dataset) | Body Words (Obs / Floor) | Abstract (Obs / Cap) | Cited Refs (`.bib`) | Display Eqs (`0` `\_`) | Factorial Cells (`R`) / MI | `compare-venues --strict` | 7-D Gate (`Sonnet 5.5`) | Native-PDF `Sonnet 5.5` | `verify-pipeline` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M_C1`** | `JEBS` (Method, `Project_STAR`) | `7,753` / `6,500` | `199` / `200` | `38` (`60`) | `15` | `28 x 4 = 112` (`1,900`) | **`10.00/10` (`PASS`)** | **`6.843` (`PASS`)** | `0` visual/table err | **`PASS` (`29` art, `688` `\val`)** |
| **`E_C1`** | `AERA_OPEN` (Empirical, `hsls09_public`) | `8,476` / `8,000` | `111` / `150` | `57` (`89`) | `3` | `M = 5` Barnard-Rubin MI | **`9.65/10` (`PASS`)** | **`6.400` (`PASS`)** | **`CLEAN` (`0` err)** | **`PASS` (`27` art, `162` `\val`)** |
| **`M_C2_SIM`** | `STATISTICS_IN_MEDICINE` (Method, `nhanes_clinical_survey`) | `6,974` / `6,500` | `234` / `250` | `35` (`60`) | `9` | `18 x 4 = 72` (`1,900`) | **`10.00/10` (`PASS`)** | **`6.857` (`PASS`)** | `R5` cached (`$0.23`) | **`PASS` (`29` art, `497` `\val`)** |
| **`E_C2_SMR`** | `SMR_SOCIOLOGY` (Empirical, `did_els_hsls_panel`) | `8,840` / `7,000` | `181` / `200` | `56` (`73`) | `5` | `M = 5` MI + `2x2` DiD | **`10.00/10` (`PASS`)** | **`6.300` (`PASS`)** | **`CLEAN` (`0` err, `0` warn)** | **`PASS` (`24` art, `109` `\val`)** |
| **`M_C2_PSY`** | `PSYCHOMETRIKA` (Method, `TIMSS_2023`) | `6,899` / `6,500` | `247` / `250` | `46` (`60`) | `10` | `20 x 5 = 100` (`1,900`) | **`10.00/10` (`PASS`)** | **`6.743` (`PASS`)** | **`CLEAN` (`0` err)** | **`PASS` (`29` art, `671` `\val`)** |
| **`M_C2_MBR`** | `MBR` (Method, `Leiden_COVID19_EMA`) | `7,028` / `6,500` | `235` / `250` | `51` (`60`) | `9` | `18 x 3 = 54` (`1,900`) | **`9.65/10` (`PASS`)** | **`7.329` (`PASS`)** | **`CLEAN` (`0` err)** | **`PASS` (`29` art, `411` `\val`)** |
| **`M_C2_BRM`** | `BRM` (Method, `els_2002`) | `6,539` / `6,000` | `243` / `250` | `34` (`60`) | `11` | `22 x 3 = 66` (`1,900`) | **`10.00/10` (`PASS`)** | **`7.129` (`PASS`)** | **`CLEAN` (`0` err)** | **`PASS` (`29` art, `473` `\val`)** |
| **`M_C2_PM`** | `PSYCHOLOGICAL_METHODS` (Spawned, `hsls09_public`) | `7,003` / `7,000` | `245` / `250` | `39` (`60`) | `12` | `14 x 4 = 56` (`1,900`) | **`9.65/10` (`PASS`)** | **`6.957` (`PASS`)** | **`CLEAN` (`0` err)** | **`PASS` (`29` art, `453` `\val`)** |
| **`E3_C2`** | `AERA_OPEN` *(Brief Research Note, `hsls09_public`)* | `1,841` *(6p PDF)* | `148` / `150` | `24` (`52`) | `3` | Certified `M_C2_PM` Plugin | Brief Note PDF | Cross-Study W3C PROV | Verified Table 1 & Fig. 1 | **`PASS` (`14` art, `29` `\val`)** |

---

## 4. Reproducibility & Offline Verification Commands (`$0` API Spend)

```bash
# 1. Strict Venue-Corpus Parity verification across all 8 V10 target journals ($0 API spend)
python -m qmars compare-venues \
  --run-dir output/v10_m6_cycle1_pilot/m_c1_jebs/candidates/candidate_01_estimand_matched_site_fe_reml_mundlak_aipw_ics \
  --run-dir output/v10_m6_cycle1_pilot/e_c1_aera_open \
  --run-dir output/v10_m6_cycle2_expansion/m_c2_statistics_in_medicine/candidates/candidate_01_few_psu_informative_weight_variance_crossover \
  --run-dir output/v10_m6_cycle2_expansion/e_c2_smr \
  --run-dir output/v10_m6_cycle2_expansion/m_c2_psychometrika/candidates/candidate_01_pv_conditioning_mismatch_jrr_multilevel \
  --run-dir output/v10_m6_cycle2_expansion/m_c2_mbr/candidates/candidate_01_mnar_ema_dynamic_estimator_breakdown \
  --run-dir output/v10_m6_cycle2_expansion/m_c2_brm/candidates/candidate_01_cluster_conditional_coverage_imbalance_diagnosti \
  --run-dir output/v10_m6_cycle2_expansion/m_c2_psychological_methods/candidates/candidate_01_spawned \
  --strict

# 2. Cryptographic W3C PROV + RO-Crate + PDF SHA-256 verification across all 9 V10 bundles ($0 API spend)
for d in \
  output/v10_m6_cycle1_pilot/m_c1_jebs/candidates/candidate_01_estimand_matched_site_fe_reml_mundlak_aipw_ics \
  output/v10_m6_cycle1_pilot/e_c1_aera_open \
  output/v10_m6_cycle2_expansion/m_c2_statistics_in_medicine/candidates/candidate_01_few_psu_informative_weight_variance_crossover \
  output/v10_m6_cycle2_expansion/e_c2_smr \
  output/v10_m6_cycle2_expansion/m_c2_psychometrika/candidates/candidate_01_pv_conditioning_mismatch_jrr_multilevel \
  output/v10_m6_cycle2_expansion/m_c2_mbr/candidates/candidate_01_mnar_ema_dynamic_estimator_breakdown \
  output/v10_m6_cycle2_expansion/m_c2_brm/candidates/candidate_01_cluster_conditional_coverage_imbalance_diagnosti \
  output/v10_m6_cycle2_expansion/m_c2_psychological_methods/candidates/candidate_01_spawned \
  output/v10_m6_cycle2_expansion/e3_c2_certified_transfer_note; do
  python -m qmars verify-pipeline --run-dir "$d"
done

# 3. Full offline regression, self-test, lint, 7-bit ASCII, sealed-file & public-path gates ($0 API spend)
pytest -q tests/test_v10_*.py tests/test_v9_*.py tests/test_v8_*.py tests/test_venues.py tests/test_latex_repair.py
python -m src.host_selftest
ruff check qmars/ src/research/venue_parity.py src/research/canonical_bibliography.py src/research/sanity_oracle.py src/research/empirical_review_gate.py src/research/methods_review_gate.py src/research/archetypes.py src/empirical_causal_designs.py tests/test_v10_*.py
python scripts/audit_public_paths.py
```
