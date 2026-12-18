# QMARS Version 11 (`v11.0.0`) Architecture & Zero-Cost Editorial-Excellence Report

- **System:** `QMARS` (*Quantitative Methods Automated Research System*, `v11.0.0`, Unified Kernel `11.0.0`)
- **Branch:** `v11/editorial-excellence-loop`
- **API Budget Spend:** **`$0.0000`** (`100%` deterministic local execution across `M1`--`M6`, `SymPy` symbolic proofs, single-process multi-core CRAN R batch estimation, 2D faceted Matplotlib lattice figures, `PyMuPDF` vector visual geometry audits, `qmars revise-rr --offline`, and `qmars ingest-venue`).

---

## 1. Architectural Upgrades in QMARS `v11.0.0` (`M1`--`M6`)

1. **`M1` — Pre-Freeze Micro-Benchmarker, Python AST Protocol-Code Fidelity Gate & Batch CRAN R Executors (`src/research/protocol_fidelity.py`, `r_helpers/cran_batch_estimators.R`, `src/research/reference_packages.py`):**
   - `prefreeze_micro_benchmark` and `reconcile_protocol_before_freeze` time and stability-test candidate estimator arms (`R_probe = 8`) *prior* to `SimulationProtocol.digest()` lock-in so frozen protocols never promise cells or arms that time out during confirmatory runs.
   - `verify_protocol_code_ast_fidelity` parses `generated_sim.py` via Python `ast` and audits `frozen_protocol.json` against `results.json`, catching silent closed-form approximations (e.g., DerSimonian-Laird substituting for REML MixedLM) and post-freeze cell truncation, wired directly into `src/research/methods_review_gate.py`.
   - `run_cran_monte_carlo_batch` + `r_helpers/cran_batch_estimators.R` execute official CRAN packages (`lme4::lmer`, `clubSandwich::vcovCR(type="CR2")` + Satterthwaite df, `survey::svyglm`, `lavaan::sam` Local-SAM/Croon, `mice::mice` + `mice::pool`) across an entire replicate batch inside **one `Rscript` invocation** (`~50x` faster than per-replicate R startup: `150` real CRAN fits in `2.64s`).
2. **`M2` — 2D Faceted Small-Multiples Lattice Graphics, Design-Aware Empirical Plot Grammar & `PyMuPDF` Vector Visual Gate (`src/research/faceted_displays.py`, `src/figure_contract.py`):**
   - `render_faceted_simulation_grid` factors crossed factorial scenarios (`12`--`100` cells) into 2D `Row x Col` conditioning subplots (or horizontal Cleveland full-grid layouts), plotting **100% of evaluated scenarios** with nominal `95% +- 1.96 * MCSE` gray bands and non-overlapping figure-top legends.
   - `audit_pdf_visual_geometry` inspects rendered vector PDFs via `PyMuPDF` (`fitz`) at `$0.00` for text-span bounding-box overlaps, page-edge clipping, raw `snake_case`/parameter token leaks, and caption-vs-plotted scenario count overclaims.
   - Design-aware empirical forest and propensity-overlap labels automatically adapt to cross-cohort `DID_GAP_CHANGE` designs without leaking experimental `"treatment effect"` or `"Treated students"` wording.
3. **`M3` — `SymPy` Computer-Algebra Symbolic Proof & Asymptotic Bias Verifier (`src/research/symbolic_proof_verifier.py`, `python -m qmars verify-theory`):**
   - Algebraically proves 6 core quantitative-methodology theorem families in `SymPy` (`ics_iate_cate_divergence`, `croon_attenuation_correction`, `nickell_ar1_within_bias` [exact Nickell 1981 Eq. 18 finite-$T$ and $O(1/T)$ limit], `informative_weight_variance_crossover`, `omitted_variable_cinelli_hazlett_bound`, and `hierarchical_conformal_exchangeability`), executes optional custom `verify_theory.py` scripts, checks numerical alignment against `results.json`, and chains `symbolic_proof_report.json` into W3C PROV (`qmars/provenance_dag.py`).
4. **`M4` — 3-Table Empirical Standard (`Table 3` Heterogeneity + Negative-Control Placebo + `M = 20` Chained MICE + `HSLS:09` School Fingerprint Clusters) (`src/empirical_causal_designs.py`, `qmars/venue_loop.py`):**
   - `reconstruct_pseudo_school_clusters` recovers pseudo-school IDs from invariant school-level scale fingerprints when public-use NCES releases suppress `SCH_ID` (recovering `G = 935` schools across `n = 23,503` real `HSLS:09` students, `mean = 25.14`, `median = 25.0`, `singleton_fraction = 0.0086`).
   - `execute_empirical_heterogeneity_and_placebo_suite` + `ensure_empirical_table3_heterogeneity_placebo` emit 100% `\val{}`-locked `tables/cau_tab3_heterogeneity_placebo.tex` reporting subgroup moderation with Benjamini-Hochberg FDR $q$-values (Panel A) and pre-exposure negative-control placebo falsification (Panel B), alongside `M = 20` Barnard-Rubin MICE and explicit overlap-trimming bounds (`[trim_lower, trim_upper]`).
5. **`M5` — 3-Referee Adversarial `R&R` Engine & Point-by-Point `RESPONSE_TO_REVIEWERS.pdf` (`qmars/rr_loop.py`, `python -m qmars revise-rr --offline`):**
   - Evaluates any methodological or empirical study bundle through 3 specialized referee personas (*Mathematical Statistician*, *Domain & Identification Scholar*, *Graphics & Reproducibility Editor*) + *Associate Editor* (`editor_decision_letter.json`), executes `$0.00` surgical upgrades, recompiles `paper.pdf`, compiles `RESPONSE_TO_REVIEWERS.pdf`, and re-seals W3C PROV + RO-Crate provenance.
6. **`M6` — Zero-Shot PDF Corpus Venue Ingester (`qmars/venue_ingest.py`, `python -m qmars ingest-venue`):**
   - Profiles any folder of real published journal PDFs at `$0.00` (`pypdf`) to emit pure 7-bit ASCII `VenueProfile` YAMLs (`data_registry/venues/jree.yaml` for *Journal of Research on Educational Effectiveness* and `data_registry/venues/jem.yaml` for *Journal of Educational Measurement*, profiled from `20` real published PDFs).

---

## 2. Live `$0.0000` V11 `revise-rr --offline` Showcase Verification Summary

| Showcase Study (`output/v11_zero_cost_showcase/`) | Venue | Referee Items | Decision | PyMuPDF Visual Overlaps (Before -> **After**) | `SymPy` Proofs | `VenueParity` | `verify-pipeline` (`Art.` / `\val{}`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v11_rr_psychometrika`** | `PSYCHOMETRIKA` | **`4 / 4`** | **`READY_FOR_ACCEPTANCE`** | `12` -> **`0`** (`20/20` 2D faceted) | **`4`** | **`10.00 / 10`** | **`PASS` (`34` / `671`)** |
| **`v11_rr_mbr`** | `MBR` | **`4 / 4`** | **`READY_FOR_ACCEPTANCE`** | `26` -> **`0`** (`18/18` 2D faceted) | **`3`** | **`9.65 / 10`** | **`PASS` (`34` / `411`)** |
| **`v11_rr_brm`** | `BRM` | **`4 / 4`** | **`READY_FOR_ACCEPTANCE`** | `17` -> **`0`** (`22/22` full-grid) | **`4`** | **`10.00 / 10`** | **`PASS` (`34` / `473`)** |
| **`v11_rr_smr`** | `SMR_SOCIOLOGY` | **`4 / 4`** | **`READY_FOR_ACCEPTANCE`** | `0` -> **`0`** (Table 3 + `M=20` MICE) | **`5`** | **`10.00 / 10`** | **`PASS` (`30` / `158`)** |
| **`v11_rr_aera_open`** | `AERA_OPEN` / `JREE` | **`4 / 4`** | **`READY_FOR_ACCEPTANCE`** | `0` -> **`0`** (Table 3 + `M=20` MICE) | **`5`** | **`9.65` (`10.0` `JREE`)** | **`PASS` (`33` / `169`)** |

---

## 3. CLI Quick Reference (`v11.0.0`, `$0.00` Non-Cost Commands)

```bash
# 1. Verify governing SymPy symbolic propositions & custom verify_theory.py ($0.00)
python -m qmars verify-theory --run-dir <study_dir>

# 2. Run 3-Referee adversarial R&R audit, surgical upgrades & RESPONSE_TO_REVIEWERS.pdf ($0.00)
python -m qmars revise-rr --run-dir <study_dir> --offline

# 3. Profile any folder of real published journal PDFs into a pure-ASCII VenueProfile ($0.00)
python -m qmars ingest-venue --pdf-dir <folder_of_pdfs> --venue-id <VENUE_ID> --full-name "<Journal Title>" --register

# 4. Run deterministic venue-corpus parity & cryptographic W3C PROV verification ($0.00)
python -m qmars compare-venues --run-dir <study_dir> --strict
python -m qmars verify-pipeline --run-dir <study_dir>
```
