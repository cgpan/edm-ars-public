# QMARS Version 9 (`v9.0.0`) Architecture, Pricing Audit & Dual-Track Certification Report

**Release:** `v9.0.0` (branched from `v8.0.0` @ `0a8efff` onto `v9/unified-architecture`)  
**Routing Stack Certified in M6:** Anthropic Claude Sonnet 5.5 (`claude-sonnet-5-5`) + Claude Haiku 5.5 (`claude-haiku-5-5`) with ephemeral prompt caching  
**Offline Regression Suite:** `370+` offline unit/integration tests (`251/251` dedicated V7 + V8 + V9 + venue tests), `10/10` `src.host_selftest`, `0` `ruff` errors, `0` sealed-file diff lines

---

## 1. Executive Summary

QMARS `v9.0.0` unifies the empirical secondary-data research pipeline (`src/`) and the quantitative methodological simulation pipeline (`src/research/`) onto a single **Unified Research Kernel (`qmars/kernel/`)** with **always-on W3C PROV-O + RO-Crate 1.1 cryptographic lineage (`python -m qmars verify-pipeline`)**, **standard non-ADEMP social-science framing by default** (`--preregister` and `--ademp` opt-in), **interactive human-in-the-loop confirmation by default** (`discover -> confirm -> run`, with `--hands-off` opt-in), **first-class empirical discovery and certified econometric causal batteries** (Staggered DiD, Sharp/Fuzzy RD, IV/2SLS + Anderson-Rubin), **all 6 methodological study archetypes**, and a **closed-loop Scientific Knowledge Graph v3 (`v9-findings-memory/3`)** bridging empirical threats into data-calibrated Monte Carlo benchmarks (`qmars spawn-methods --from-empirical`) and transferring SHA-256-pinned certified estimators back to empirical datasets (`CertifiedEstimatorRegistry`).

Across the live Milestone M6 certification suite on Claude Sonnet 5.5 + Claude Haiku 5.5 (`output/v9_m6_certification/certification_summary.json`):

- **`6/6` (`100%`) pipeline bundles passed `python -m qmars verify-pipeline`** offline (`$0` API spend), verifying every SHA-256 artifact digest, W3C PROV-O activity graph, RO-Crate 1.1 entity manifest, append-only `pipeline_trace.jsonl` hash chain, and `972` `\val{}` macro-to-artifact-to-script lineage links. Twice during certification, `verify-pipeline` caught post-seal edits immediately (`exit 1`) until the bundle was re-sealed.
- **`3/3` (`100%`) live methodological studies (`M1`, `M2`, `M3`) passed the calibrated 7-D Methods Paper Review Gate** with medians **`6.586`**, **`6.757`**, and **`6.757`** (`>= 6.20` gate, **`0` failed dimensions** across all 21 dimension evaluations), using standard non-ADEMP social-science framing.
- **Native-PDF multimodal `claude-sonnet-5-5` falsifier audits** certified **`0` errors (`CLEAN`)** on both `E1` (`hsls09_public`, *AERA Open*, 30 pages, 600 `\val{}` keys) and `M2` (`ESS_Round_6_2012` `n = 53,082`, *Statistics in Medicine*, `assumption_relaxation`, `R = 1,900`), `1` minor error each on `M1` (*JEBS*, `Project_STAR` `n = 15,587`, `R = 1,900`) and `M3` (*Psychological Methods*, spawned from `E1`), and corroborated `src/release.py`'s fail-closed `Release: NO` block on `E2` (*Sociological Methods & Research*, `did_els_hsls_panel`).
- **Live V9 self-healing & bidirectional loop verified:** During `M2`, V9's new `[CROSS_ARM_SE_EXPLOSION]` Sanity Oracle guard caught a `12.24x` variance explosion on attempt 1 and self-healed on attempt 2. In Study 5 (`E1 -> M3 -> CertifiedEstimatorRegistry -> E3`), `qmars spawn-methods --from-empirical` extracted real HSLS:09 structural moments (`n = 14,042`, `G = 185`, `ICC = 0.0949`, missingness `40.25%`) from `E1`, executed `M3`, certified `fe_cluster_robust_v9` (`0.956` baseline coverage, `0.940` coverage under cluster confounding), transferred it back onto `E1`'s HSLS:09 analytic frame (`ATT = +0.03069`, `SE = 0.00700`, `p = 1.28e-5`), and verified all **4 typed Scientific KG v3 relational edge classes**.
- **Penny-verified live API spend:** **`$22.48` net** across all 6 final certified bundles (`$24.34` gross including `$1.86` pre-flat-copy Docker import diagnostics), leaving `~$27.06` of the `~$51.40` Anthropic balance untouched. Ephemeral prompt caching on the 150k-167k token falsifier evidence prefix cut repeat `claude-sonnet-5-5` native-PDF verification calls by **73%** (from `~$0.49` to `$0.128-$0.150` per pass).

---

## 2. Offline Architectural Milestones (`M0-M5`, `$0` API Spend)

| Milestone | Key Modules Added / Upgraded | Core Architectural Capabilities Delivered | Offline Verification |
|---|---|---|---|
| **M0 — V8 Defect Closure & Framing Defaults** | `src/research/phase2_orchestrator.py`, `src/research/sanity_oracle.py`, `src/figure_contract.py`, `src/agents/analyst.py`, `scripts/scan_sandbox_imports.py` | Standard non-ADEMP social-science framing by default (`--preregister` & `--ademp` opt-in); interactive `discover -> confirm -> run` default (`--hands-off` opt-in); paired `2 x MCSE` prose/table sync; Anthropic + DeepSeek multimodal figure vision audit & 2-line wrapping; empirical Figure 3 `"on y"` human-label resolution; `>6x` `CROSS_ARM_SE_EXPLOSION` Sanity Oracle guard; flat-copy Docker sandbox export for `empirical_causal_designs.py`. | `tests/test_v9_m0_defect_closure.py` (`6/6` passed) |
| **M1 — Unified Kernel & Skill Graph** | `qmars/kernel/{contracts,dag,llm,sandbox_runner,skill_bridge}.py`, `skills/methodology/*/SKILL.md` | Shared hash-verified `ResearchDAG` (`--resume` + automatic downstream cascade invalidation), `UnifiedLLMRouter` bridging methodological & empirical stages, `UnifiedSandboxRunner` (network-disabled Docker + BLAS-capped host subprocess), and 6 new pure-ASCII methodology skills (`87` total acyclic `SKILL.md` units). | `tests/test_v9_m1_unified_kernel.py` (`5/5` passed) |
| **M2 — Cryptographic Provenance & `verify-pipeline`** | `qmars/provenance_dag.py`, `qmars/cli.py` | Always-on `env_lock.json`, hash-chained `pipeline_trace.jsonl`, `\val{}` macro-to-artifact-to-script `macro_lineage.json`, W3C PROV-O `provenance_manifest.json`, RO-Crate 1.1 `ro-crate-metadata.json`, `PIPELINE_TRACE.md`, and `$0` offline `python -m qmars verify-pipeline` CLI. | `tests/test_v9_m2_provenance_and_verify.py` (`2/2` passed) |
| **M3 — First-Class Empirical Discovery, Venues & Causal Suites** | `qmars/empirical_design.py`, `src/empirical_causal_designs.py`, `src/research/empirical_review_gate.py`, `data_registry/venues/*.yaml` | Zero-peeking schema-only `qmars discover --track empirical`, `frozen_empirical_design.json` + `reconcile_empirical_deviations` (`CLM_EMP_DESIGN_PROVENANCE`), 4 domain-general venues (`JASA_APPLICATIONS`, `PSYCHOLOGICAL_SCIENCE`, `AJE_EPIDEMIOLOGY`, `SMR_SOCIOLOGY`), full-PDF 7-D Empirical Review Gate, and certified Staggered DiD (`staggered_did_att_gt`), Sharp/Fuzzy RD (`rd_local_linear_battery`), and IV/2SLS + Anderson-Rubin (`iv_2sls_battery`) batteries. | `tests/test_v9_m3_empirical_track.py` (`3/3` passed) |
| **M4 — Multi-Archetype Methodological Engine** | `src/research/archetypes.py`, `src/research/reference_packages.py` | Tailored contracts, quantitative diagnostics (`evaluate_root_n_consistency`, `compute_pareto_frontier`, `compute_breakdown_crossover`, `verify_tutorial_code_listing`), archetype Claim Cards, full-grid `tables/sim_tab_a1_full_grid.tex`, and adaptive `figures/sim_fig3_archetype.pdf` across all 6 `GAP_TYPES`, plus canonical `statsmodels` CRVE/MixedLM/GEE & Barnard-Rubin MI adapters. | `tests/test_v9_m4_archetypes_and_reference_adapters.py` (`3/3` passed) |
| **M5 — Scientific KG v3 & Bidirectional Loop** | `src/findings_memory.py`, `qmars/research_loop.py`, `qmars/estimators/registry.py` | Upgraded `FindingsMemory` (`v9-findings-memory/3`, purged 41 legacy `test_*`/`tmp*` dummy refs while preserving all 320 real runs & 21 verified studies), `>= 0.90` baseline coverage-adequacy winner gate, 4 typed relational edge classes, `qmars spawn-methods --from-empirical`, and SHA-256-pinned `CertifiedEstimatorRegistry`. | `tests/test_v9_m5_kg_v3_and_research_loop.py` (`2/2` passed) |

---

## 3. Internal Token-Meter vs. Official Provider Pricing Audit (`M6-Prep`)

Prior to launching live M6 runs, every internal token-meter path (`src/cost.py`, `src/research/llm_router.py`, `qmars/kernel/llm.py`, `config.yaml`, `runs/*.yaml`, and subprocess falsifiers) was audited against official Anthropic Claude 5.5 and DeepSeek V4 Flash pricing and verified across `83/83` cost parity unit tests (`tests/test_v9_m6_token_meter_parity.py`):

| Model | Official Pricing (USD / 1M Tokens) | Discrepancies Found & Fixed Before M6 |
|---|---|---|
| **`claude-sonnet-5-5`** | `$2.00` uncached input · `$2.50` 5m cache write (`1.25x`) · `$0.10` cache read (`0.05x`) · `$10.00` output | Fixed `config.yaml` (`cached_input` `0.20 -> 0.10`, added explicit `cache_write: 2.50`); fixed `Phase2LLMRouter._call_anthropic` disjoint token accounting (`prompt_tokens = input + cache_read + cache_creation`); enabled `cache_control: {"type": "ephemeral"}` in `Phase2LLMRouter` and `scripts/v7_falsifier_check.py`. |
| **`claude-haiku-5-5`** | `<= 100k` input: `$0.10 / $0.125 / $0.01 / $0.50`<br>`> 100k` input (`5x`): `$0.50 / $0.625 / $0.05 / $2.50` | Added explicit `cache_write` (`$0.125` standard / `$0.625` `>100k`) and `> 100,000` input-token `5x` long-context tier enforcement inside `Phase2LLMRouter` (`src/research/llm_router.py`), matching `src/cost.py` to 6 decimal places. |
| **`deepseek-flash`** *(DeepSeek V4 Flash)* | Off-peak: `$0.15 / $0.003 / $0.60`<br>Peak (`01:00-04:00` & `06:00-10:00` UTC Mon-Fri, `2x`): `$0.30 / $0.006 / $1.20` | Fixed `src/research/llm_router.py` `cached_input` (`$0.015 -> $0.003`, eliminating `5x` cache overcharge) and added UTC Mon-Fri peak-window `2x` multiplier (`$0.30 / $0.006 / $1.20`) so `Phase2LLMRouter` and `src/cost.py` agree identically. |
| **Subprocess Falsifiers** | `scripts/v7_falsifier_check.py` & `methodology_display_first.py` | Wired `v7_falsifier_check.py` subprocess token usage directly into `Phase2BudgetTracker` + `token_usage.jsonl`, closing a previously unmetered post-hoc audit path. |

---

## 4. Live Dual-Track Certification Scorecard (`M6`, Sonnet 5.5 + Haiku 5.5)

All M6 artifacts reside under `output/v9_m6_certification/` with machine-readable summary `output/v9_m6_certification/certification_summary.json`.

| Study ID | Track & Archetype | Target Venue & Dataset | Execution & Self-Heal Highlights | Text Falsifier | `claude-sonnet-5-5` Native-PDF Falsifier | Calibrated 7-D Review Gate | `qmars verify-pipeline` | Verified Spend (USD) |
|---|---|---|---|---|---|---|---|---|
| **`E1_causal_hsls`** | Empirical (`causal_soo`) | *AERA Open* (`hsls09_public`, `n = 14,042`) | Interactive `discover -> confirm -> freeze` (`d6117e47...`); Docker `edm-ars-sandbox:r4` M1-M5 engine (`0` retries); 30-page APA7 PDF (`600` `\val{}` keys); **`Release: YES`** (`0` critical, `0` major); zero `"on y"` figure labels. | N/A (native PDF primary) | **`CLEAN` (`0` errors, `1` warning)** | `6.000` median (`0` failed dims; ID clarity `7.0`, lineage `6.3`; flagged public-use pseudo-cluster threat -> spawned `M3`) | **`PASS`** (`22` artifacts, `93` chained macros) | **`$3.0114`** |
| **`E2_did_smr`** | Empirical (`causal_did`) | *Sociological Methods & Research* (`did_els_hsls_panel`) | Interactive `discover -> confirm -> freeze` (`85739331...`); Docker M8/M9/M10 Gap-in-Gaps DiD; **`Release: NO`** (fail-closed `src/release.py` blocked missing balance/overlap displays & figure outlier scale; `reconcile_empirical_deviations` verified). | N/A (native PDF primary) | `DIRTY` (`2` errors — corroborated `Release: NO` figure outlier) | `5.300` median (`passed = False`, `display = 3.9` — corroborated `Release: NO`) | **`PASS`** (`17` artifacts, `87` chained macros) | **`$1.8970`** |
| **`M1_b2_upgrade_jebs`** | Methodology (`neutral_comparison`) | *JEBS* (`Project_STAR`, `n = 15,587`, `R = 1,900`) | Pre-freeze Haiku red-team patch; `R = 25` Sanity Oracle `PASS`; `R = 1,900` across 6 DGPs x 4 arms (`iATE` vs `cATE`, FE/EB/AIPW); V9 full-grid `sim_tab_a1_full_grid.tex` (`0` missing macros); standard non-ADEMP framing. | `2` errors (`3` warnings) | `1` error (`4` warnings; 1 qualitative Discussion table row) | **`PASS` (`6.586` median, `0` failed dims)** | **`PASS`** (`26` artifacts, `288` chained macros, `6` trace events) | **`$6.8377`** |
| **`M2_relaxation_ess_sim`** | Methodology (`assumption_relaxation`) | *Statistics in Medicine* (`ESS_Round_6_2012`, `n = 53,082`, `R = 1,900`) | **Live `[CROSS_ARM_SE_EXPLOSION]` self-heal** (`12.24x` caught on attempt 1 -> healed on attempt 2); `R = 1,900` + `53,082`-respondent 29-country ESS illustration; `sim_tab_a1_full_grid.tex` + `sim_fig3_archetype.pdf`; `152,685`-token prompt cache hit (`$0.128`); **admitted to KG v3**. | **`CLEAN` (`0` errors, `5` warnings)** | **`CLEAN` (`0` errors, `3` warnings)** | **`PASS` (`6.757` median, `0` failed dims)** | **`PASS`** (`27` artifacts, `274` chained macros, `6` trace events) | **`$6.7032`** |
| **`M3_spawned_from_e1`** | Loop Bridge (`spawn-methods`, `assumption_relaxation`) | *Psychological Methods* (`hsls09_public`, `n = 8,523`, `R = 250`) | Automatically spawned from `E1` moments (`n = 14,042`, `G = 185`, `ICC = 0.0949`, `missing = 40.25%`, `prev = 58.73%`); 15 cells (`896` `\val{}` keys); `119,964`-token prompt cache hits (`$0.087-$0.130`); certified `fe_cluster_robust_v9` (`cov = 0.956`). | **`CLEAN` (`0` errors, `4` warnings)** | `1` error (`3` warnings; 1 raw variable code in prose) | **`PASS` (`6.757` median, `0` failed dims)** | **`PASS`** (`26` artifacts, `229` chained macros, `4` trace events) | **`$4.0276`** |
| **`E3_followup_transfer`** | Loop Bridge (`CertifiedEstimatorRegistry` transfer) | Follow-up on `E1` (`hsls09_public`, `n = 14,042`, `925` clusters) | Verified SHA-256 code pin (`7bf9dbff...`) & protocol SHA-256 (`d218799c...`) of `fe_cluster_robust_v9`; executed on `E1` `analysis_frame.csv` yielding **`ATT = +0.03069` (`SE = 0.00700`, 95% CI `[+0.01696, +0.04442]`, `p = 1.28e-5`)**; recorded cross-run W3C PROV lineage & KG v3 `SUPERSEDES_OR_EXTENDS` edge. | Deterministic transfer | Deterministic transfer | Cross-run sensitivity extension of `E1` | **`PASS`** (`10` artifacts, `1` chained macro) | **`$0.0000`** *(local CPU)* |

### Scientific Knowledge Graph v3 (`output/v9_m6_certification/m6_kg_v3.yaml`) Verification

All four typed relational edge classes introduced in V9 M5 were exercised and verified live during M6 (`8` live relational edges persisted alongside the clean `v9-findings-memory/3` base):
1. `IDENTIFIES_METHODOLOGICAL_THREAT`: `e1_causal_hsls -> threat:57523ecc5ab20c5a` (*reconstructed pseudo-school clustering `G = 185`, `ICC = 0.095`, `validated = False`*)
2. `CALIBRATED_FROM_DATASET`: `m3_spawned_from_e1 -> e1_causal_hsls` (*HSLS:09 structural moments + upstream `provenance_manifest.json` SHA-256*)
3. `BENCHMARKS_ESTIMATOR`: `m3_spawned_from_e1 -> estimator:fe_cluster_robust_v9` (*baseline coverage `0.956 >= 0.90`, code SHA-256 `7bf9dbffc873aa33...`*)
4. `SUPERSEDES_OR_EXTENDS`: `e3_followup_transfer -> e1_causal_hsls` (*within-cluster FE sensitivity transfer `ATT = +0.03069`, `SE = 0.00700`*)

---

## 5. Live Defects Discovered & Closed During M6 Certification

Running live Docker-sandboxed empirical studies and native-PDF `claude-sonnet-5-5` audits exposed four real-world integration defects that offline mocks had not triggered; all four were fixed and verified during M6:

1. **Flat-Copy Docker Sandbox Helper Import (`src/analysis_helpers.py`, `src/agents/analyst.py`, `scripts/scan_sandbox_imports.py`):** `copy_sandbox_helpers` copies `analysis_helpers.py` flat into `/workspace/` inside `edm-ars-sandbox:r4` without `src/`. Wrapped `from src.empirical_causal_designs import ...` in a flat-import fallback, added `empirical_causal_designs.py` to `copy_sandbox_helpers`, and registered `empirical_causal_designs` in `FIRST_PARTY_MODULES`.
2. **Ephemeral Prompt Caching & `mtime` Reuse on Native-PDF Falsifiers (`scripts/v7_falsifier_check.py`, `src/research/phase2_orchestrator.py`):** Placed the static 150k-167k token evidence-pack block (`payload["prompt"]`) with `cache_control: {"type": "ephemeral"}` ahead of the recompiled PDF block so both text-mode and native-PDF re-checks share a 95%-discounted cached prefix (`$0.10/MTok` vs. `$2.00/MTok`), cutting `M3`'s end-to-end cost from `$6.84` to `$4.03`.
3. **Methodological `[[TABLE:...]]` / `[[FIGURE:...]]` Callout & `(ADEMP)` Heading Normalizer (`src/research/phase2_orchestrator.py`):** Added deterministic normalization in `compile_candidate_latex_pdf` converting empirical-style `[[TABLE:<id>]]` / `[[FIGURE:<id>]]` tokens into `Table~\ref{tab:<id>}` / `Figure~\ref{fig:<id>}`, stripped parenthesized `(ADEMP)` from venue headings when `--ademp` is off, and restricted Discussion to structured prose decision rules rather than unverified inline `tabular` blocks.
4. **Full Rendered PDF + Lineage Bundle Context in 7-D Empirical Review Gate & Nested Moment Parsing (`src/research/empirical_review_gate.py`, `qmars/research_loop.py`):** Upgraded `score_empirical_study` to inspect full rendered `paper.pdf` text (`<= 85k` chars) + verified provenance/display metadata rather than a `24k`-char `paper.tex` prefix, and updated `extract_empirical_moments_and_threats` to parse nested `results["icc"]` dictionaries on public-use NCES datasets.

---

## 6. Reproducibility & Verification Commands

```bash
# 1. Offline cryptographic verification across all 6 M6 bundles ($0 API spend)
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/e1_causal_hsls
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/e2_did_smr
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/m1_b2_upgrade_jebs/candidates/candidate_01_iate_cate_fe_eb_aipw_star
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/m2_relaxation_ess_sim/candidates/candidate_01_informativeness_gated_estimator_selection
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/m3_spawned_from_e1/candidates/candidate_01_spawned
python -m qmars verify-pipeline --run-dir output/v9_m6_certification/e3_followup_transfer

# 2. Offline regression, self-test, lint, sealed-file & public-path gates ($0 API spend)
pytest -q tests/test_v7_*.py tests/test_v8_*.py tests/test_v9_*.py tests/test_venues.py
python -m src.host_selftest
ruff check qmars/ src/empirical_causal_designs.py src/research/archetypes.py src/research/empirical_review_gate.py tests/test_v9_*.py
python scripts/audit_public_paths.py
```
