# QMARS Version 11 (`v11.0.0` / `v11.1.0`) Architecture, Symbolic-Proof & Live `10 / 10`-Venue Editorial-Excellence Report

- **System:** `QMARS` (*Quantitative Methods Automated Research System*, `v11.0.0`, Unified Kernel `11.0.0`)
- **Branch:** `v11/editorial-excellence-loop`
- **Live Subscription-CLI Backend:** `CLAUDE_BACKEND=cli` via `src/claude_cli_backend.py` (`claude -p`, `claude-sonnet-5-5` + `claude-haiku-5-5`, `CLAUDE_CLI_MAX_CONCURRENCY=1`, `CLAUDE_ALLOW_PAID_FALLBACK=false`)
- **Total Billed API Spend:** **`$0.0000`** (`0` paid API tokens billed across all `M1`--`M6` offline builds, single-process multi-core CRAN R batch benchmarks, `SymPy` proofs, `PyMuPDF` vector visual geometry audits, AND **`492` ledgered calls / `761` `token_usage.jsonl` rows** across all 7 live Wave 1 + Wave 2 subscription-CLI flagship studies covering **`$52.5481`** in API-equivalent compute value at `$0.00`).

---

## 1. Architectural Upgrades in QMARS `v11.0.0` (`M1`--`M6` + `L0`--`L5`)

1. **`M1` & `L2` — Pre-Freeze Micro-Benchmarker, Python AST Protocol-Code Fidelity Gate & Batch CRAN R Executors (`src/research/protocol_fidelity.py`, `r_helpers/cran_batch_estimators.R`, `src/research/reference_packages.py`):**
   - `prefreeze_micro_benchmark` and `reconcile_protocol_before_freeze` time and stability-test candidate estimator arms (`R_probe = 8`) *prior* to `SimulationProtocol.digest()` lock-in so frozen protocols never promise cells or arms that time out during confirmatory runs.
   - `verify_protocol_code_ast_fidelity` parses `generated_sim.py` via Python `ast` and audits `frozen_protocol.json` against `results.json`, catching silent closed-form approximations (e.g., DerSimonian-Laird substituting for REML MixedLM) and post-freeze cell truncation, wired directly into `src/research/methods_review_gate.py`.
   - `run_cran_monte_carlo_batch` + `r_helpers/cran_batch_estimators.R` execute official CRAN packages (`lme4::lmer`, `clubSandwich::vcovCR(type="CR2")` + Satterthwaite df, `survey::svyglm`, `lavaan::sam` Local-SAM/Croon, `mice::mice` + `mice::pool`) across an entire replicate batch inside **one `Rscript` invocation** (`~50x` faster than per-replicate R startup: `53,200` converged CRAN `lme4` + `clubSandwich` CR2 fits on `M_V11_JEBS_CRAN`).
2. **`M2` — 2D Faceted Small-Multiples Lattice Graphics, Design-Aware Empirical Plot Grammar & `PyMuPDF` Vector Visual Gate (`src/research/faceted_displays.py`, `src/figure_contract.py`):**
   - `render_faceted_simulation_grid` factors crossed factorial scenarios (`12`--`100` cells) into 2D `Row x Col` conditioning subplots (or horizontal Cleveland full-grid layouts), plotting **100% of evaluated scenarios** with nominal `95% +- 1.96 * MCSE` gray bands and non-overlapping figure-top legends.
   - `audit_pdf_visual_geometry` inspects rendered vector PDFs via `PyMuPDF` (`fitz`) at `$0.00` for text-span bounding-box overlaps, page-edge clipping, raw `snake_case`/parameter token leaks, and caption-vs-plotted scenario count overclaims (`55 -> 0` collisions across all V11 bundles).
3. **`M3` — `SymPy` Computer-Algebra Symbolic Proof & Asymptotic Bias Verifier (`src/research/symbolic_proof_verifier.py`, `python -m qmars verify-theory`):**
   - Algebraically proves 7 core quantitative-methodology theorem families in `SymPy` (`ics_iate_cate_divergence`, `croon_attenuation_correction`, `nickell_ar1_within_bias` [exact Nickell 1981 Eq. 18 finite-$T$ and $O(1/T)$ limit], `informative_weight_variance_crossover`, `omitted_variable_cinelli_hazlett_bound`, `hierarchical_conformal_exchangeability`, and `fair_cate_l2_dual_projection`), executes LLM-authored `verify_theory.py` scripts (`SYMPY_THEORY_VERIFIED`), checks numerical alignment against `results.json`, and chains `symbolic_proof_report.json` into W3C PROV (`qmars/provenance_dag.py`).
4. **`M4` — 3-Table Empirical Standard (`Table 3` Heterogeneity + Negative-Control Placebo + `M = 20` Chained MICE + `HSLS:09` School Fingerprint Clusters) (`src/empirical_causal_designs.py`, `qmars/venue_loop.py`):**
   - `reconstruct_pseudo_school_clusters` recovers pseudo-school IDs from invariant school-level scale fingerprints when public-use NCES releases suppress `SCH_ID` (recovering `G = 935` schools across `n = 23,503` real `HSLS:09` students, `mean = 25.14`, `median = 25.0`, `singleton_fraction = 0.0086`).
   - `execute_empirical_heterogeneity_and_placebo_suite` + `ensure_empirical_table3_heterogeneity_placebo` emit 100% `\val{}`-locked `tables/cau_tab3_heterogeneity_placebo.tex` reporting subgroup moderation with Benjamini-Hochberg FDR $q$-values (Panel A) and pre-exposure negative-control placebo falsification (Panel B), paired with `M = 20` Barnard-Rubin MICE, outcome-attrition IPW, continuous dose-response, multi-wave pre-treatment refits, and unweighted-vs-weighted DuMouchel-Duncan contrasts (`contrast_weight_col`).
5. **`M5` & `L1` — Live & Offline 3-Referee Adversarial `R&R` Engine & Point-by-Point `RESPONSE_TO_REVIEWERS.pdf` (`qmars/rr_loop.py`, `python -m qmars revise-rr`):**
   - Evaluates any methodological or empirical study bundle through 3 specialized referee personas (*Mathematical Statistician*, *Domain & Identification Scholar*, *Graphics & Reproducibility Editor*) + *Associate Editor* (`editor_decision_letter.json`) in either `--offline` `$0.00` deterministic mode or `--live-llm` subscription-CLI AST-protected surgical section-rewriting mode (`0` raw result numerals, `0` `\_` math corruptions), recompiling `paper.pdf`, `RESPONSE_TO_REVIEWERS.pdf`, and W3C PROV + RO-Crate manifests.
6. **`M6` & `L0` — Zero-Shot PDF Corpus Venue Ingester, Author-Year Anchor Retrieval & Subscription CLI Consolidation (`qmars/venue_ingest.py`, `src/research/live_scan.py`, `src/claude_cli_backend.py`):**
   - Profiles any folder of real published journal PDFs at `$0.00` (`pypdf`) to emit pure 7-bit ASCII `VenueProfile` YAMLs (`data_registry/venues/jree.yaml` for *Journal of Research on Educational Effectiveness* and `data_registry/venues/jem.yaml` for *Journal of Educational Measurement*), automatically extracts explicit author-year anchor citations (`Author et al. (YYYY)`) from bare prompts across Crossref/Semantic Scholar/OpenAlex while unifying published-journal DOIs with OSF/arXiv preprint abstracts, and executes sequential `k_samples = 3` 7-D reviews (`concurrency = 1`) over `CLAUDE_BACKEND=cli`.

---

## 2. Cross-Generation Benchmark Trajectory (`V8` vs. `V9` vs. `V10` vs. `V11-Live` Across `10 / 10` Certified Venues)

| Generation | Venues Certified | Strict Parity `PASS` Rate | Mean Venue Parity | Perfect `10.00 / 10` (`0` Warn) | Mean 7-D `Sonnet 5.5` Score | `PyMuPDF` Visual Errors | `SymPy` Proofs | W3C PROV (`verify-pipeline`) | Billed Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V8` (`B1`--`B6`)** | `6` method | `0 / 6` (`0%`) | `0.00 / 10` | `0 / 6` | `5.84 / 10` | Unaudited | None | Partial | Paid API |
| **`V9` (`M1`--`M3`, `E1`--`E3`)** | `3` method + `3` emp | `0 / 6` (`0%`) | `1.20 / 10` | `0 / 6` | `6.18 / 10` | `10^{13}` singular CI | None | `6 / 6` | Paid API |
| **`V10` (`C1` + `C2` + `E3_C2`)** | `8` core + `1` note | `8 / 8` (`100%`) | `9.87 / 10` | `5 / 8` | `6.820 / 10` | `55` tick overlaps | None | `9 / 9` (`100%`) | Paid API |
| **`V11-Live` (Wave 1 + Wave 2)** | **`10` full venues** (`8` core + `JEM` + `JREE`) + `E3_C2` | **`10 / 10` (`100%`)** | **`10.00 / 10`** | **`10 / 10` (`100%`, `0` err, `0` warn)** | **`7.510 / 10` (7 live V11)** / `7.330` (all 10) | **`0` errors (`55 -> 0`)** | **`PASS` (`100%`)** | **`10 / 10` + `E3_C2` (`100%`)** | **`$0.0000`** |

### Complete `10 / 10` Venue Certification Matrix

| # | Target Journal (`VenueProfile`) | Track & Dataset (`n`) | `V10` Parity / 7-D | `V11` Bundle & Wave | `V11` Scale (Pages / Words / Refs / Eqs) | `compare-venues --strict` | `--text-mode` Falsifier & `PyMuPDF` | `V11` 7-D `Sonnet 5.5` ($\Delta$ vs. `V10`) | `verify-pipeline` (`Art.` / `\val{}`) |
| :-: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | *JEBS* (`JEBS`) | Method / `Project_STAR` (`4,375`) | `10.00` / `6.843` | **`M_V11_JEBS_CRAN`** *(W1)* | `37` pp / `10,964` w / `45` refs / `21` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.586` (`+0.743`)** | **`PASS` (`39` / `942`)** |
| **2** | *Journal of Educational Measurement* (`JEM`) | Method / `TIMSS_2023` (`7,581`) | *(New Zero-Shot)* | **`M_V11_JEM`** *(W1)* | `43` pp / `12,590` w / `56` refs / `17` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.771` *(Zero-Shot)*** | **`PASS` (`39` / `1,084`)** |
| **3** | *Multivariate Behavioral Research* (`MBR`) | Method / `Leiden_COVID19_EMA` (`3,941`) | `9.65` / `7.329` | **`M_V11_MBR`** *(W2)* | `38` pp / `10,271` w / `60` refs / `12` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.400` (`+0.071`)** | **`PASS` (`38` / `858`)** |
| **4** | *Psychological Methods* (`PSYCHOLOGICAL_METHODS`) | Method / `hsls09_public` (`14,042`) | `9.65` / `6.957` | **`M_V11_PM`** *(W2)* | `31` pp / `9,569` w / `49` refs / `16` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.614` (`+0.657`)** | **`PASS` (`38` / `464`)** |
| **5** | *AERA Open* (`AERA_OPEN`) | Empirical / `hsls09_public` (`14,042`) | `9.65` / `6.400` | **`E_V11_AERA_OPEN`** *(W2)* | `65` pp / `12,881` w / `68` refs / `7` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.600` (`+1.200`)** | **`PASS` (`36` / `252`)** |
| **6** | *Sociological Methods & Research* (`SMR_SOCIOLOGY`) | Empirical / `did_els_hsls_panel` (`16,862`) | `10.00` / `6.300` | **`E_V11_SMR`** *(W2)* | `51` pp / `10,132` w / `60` refs / `8` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.200` (`+0.900`)** | **`PASS` (`33` / `198`)** |
| **7** | *Journal of Research on Educational Effectiveness* (`JREE`) | Empirical / `hsls09_public` (`12,378`, `G=935`) | *(New Zero-Shot)* | **`E_V11_JREE`** *(W2)* | `52` pp / `10,244` w / `54` refs / `10` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.400` *(Zero-Shot)*** | **`PASS` (`34` / `247`)** |
| **8** | *Statistics in Medicine* (`STATISTICS_IN_MEDICINE`) | Method / `nhanes_clinical_survey` (`7,846`) | `10.00` / `6.857` | **`M_C2_SIM`** *(Core)* | `24` pp / `6,974` w / `35` refs / `9` eqs | **`10.00 / 10` (`PASS`)** | `0` math/display err | **`6.857` (`PASS`)** | **`PASS` (`29` / `497`)** |
| **9** | *Psychometrika* (`PSYCHOMETRIKA`) | Method / `TIMSS_2023` (`7,501`) | `10.00` / `6.743` | **`v11_rr_psychometrika`** | `26` pp / `6,899` w / `46` refs / `10` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`6.743` (`PASS`)** | **`PASS` (`34` / `671`)** |
| **10** | *Behavior Research Methods* (`BRM`) | Method / `els_2002` (`11,479`) | `10.00` / `7.129` | **`v11_rr_brm`** | `23` pp / `6,539` w / `34` refs / `11` eqs | **`10.00 / 10` (`PASS`)** | **`CLEAN` (`0`) / `0` VG** | **`7.129` (`PASS`)** | **`PASS` (`34` / `473`)** |

---

## 3. CLI Quick Reference (`v11.0.0`, `$0.00` Non-Cost & Subscription-CLI Commands)

```bash
# 1. Verify governing SymPy symbolic propositions & custom verify_theory.py ($0.00)
python -m qmars verify-theory --run-dir <study_dir>

# 2. Run 3-Referee adversarial R&R audit, surgical upgrades & RESPONSE_TO_REVIEWERS.pdf ($0.00 offline or live subscription CLI)
python -m qmars revise-rr --run-dir <study_dir> --offline
CLAUDE_BACKEND=cli CLAUDE_CLI_MAX_CONCURRENCY=1 CLAUDE_ALLOW_PAID_FALLBACK=false \
  python -m qmars revise-rr --run-dir <study_dir> --live-llm --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml

# 3. Profile any folder of real published journal PDFs into a pure-ASCII VenueProfile ($0.00)
python -m qmars ingest-venue --pdf-dir <folder_of_pdfs> --venue-id <VENUE_ID> --full-name "<Journal Title>" --register

# 4. Run deterministic venue-corpus parity & cryptographic W3C PROV verification ($0.00)
python -m qmars compare-venues --run-dir <study_dir> --strict
python -m qmars verify-pipeline --run-dir <study_dir>
```
