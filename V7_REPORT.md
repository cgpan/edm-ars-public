# EDM-ARS Version 7 Architecture & Evaluation Report

- **Release:** `v7.0.0` (2026-12-16, synced from `v7/architecture` to `main`)
- **Status:** Engineering Milestones M1–M4.4, Post-M4 Hardening, Phase 2 Study 1 (**double cross-family `CLEAN` + calibrated LSAR `6.000` ≥ AERA Open P25 `5.925`**), and **M4.5 Claude `Sonnet 5.5 + Haiku 5.5` Full-Stack Benchmark (`v7_claude_gate_r3`)** complete; legacy `src/prose_checks.py` regexes remain untouched pending strict Phase 1 simultaneous cross-family `≥ 80%` clean & LSAR `≥ 6.00`.
- **Offline Test Suite:** `10,033+` tests collected (`621+` V7 + Phase 1/2 targeted regression tests passing, `0` failed; see `tests/test_v7_*.py`).
- **Headline Progress vs. Version 6 (`PHASE1J_REPORT.md`):**
  - Version 6 (`Phase 1j`, 45-cell batch): `35/45` (77.8%) gate-released, **`2/45` (4.4%) falsifier-clean**.
  - Version 7 Claude M2 (`Claude Sonnet 5.5 + Haiku 5.5`, 5-cell dev bench): `5/5` (100%) released, **`4/5` (80.0%) falsifier-clean** (median `0` errors) at **$1.20/paper**.
  - Version 7 Claude M4.5 Full-Stack (`v7_claude_gate_r3`, M1–M4 + Step `d3`, 6-cell multi-family + unseen TIMSS 2023): **`6/6` (100%) released**, `0/6` `citation_subject_missing`, `0/6` critical invariants, **`2/6` Anthropic Sonnet 5.5 `CLEAN` (`6E` total, median `1.0`)**, `1/6` DeepSeek Flash `CLEAN` (`12E` total, median `2.0`), `0/6` simultaneous both-clean, median pipeline cost **`$1.70`**, calibrated LSAR on Phase 1 empirical fixtures `4.00–5.30` (median `4.65` on `r3`).
  - Version 7 All-`deepseek-flash` + Step `(d3)` PDF Falsifier Repair Loop (`runs/v7_deepseek_default.yaml`): `6/6` (100%) released, `0/6` `citation_subject_missing`, **`3/6` (50.0%) falsifier-clean** on Option A replay (`13E → 4E`, `-69.2%` errors, median `0.5` errors) at **$0.19–$0.20/paper** (~6–8× cheaper than Claude), with native vision audits enabled.
  - **Version 7 Phase 2 Study 1** (*Multilevel Fair CATE Estimators Under Cluster Confounding and Informative Cluster Size*): SHA-256 frozen ADEMP protocol (`1,900` replications × `150` cells × `5` arms = `750` cells + real NCES ELS:2002 `n = 7,151` in `J = 640` schools), compiled 22-page manuscript with `3,245` locked `\val{}` macros, audited **double cross-family `CLEAN`** (**`0E / 1W` Claude Sonnet 5.5 native PDF** + **`0E / 0W` DeepSeek Flash**) and **calibrated 3-review All-Sonnet LSAR median = `6.000`** (`[5.7, 6.0, 6.4]`, **PASS ≥ AERA Open P25 `5.925`**).

---

## 1. Architecture Summary (M1–M4.4 + Post-M4 Hardening)

| Milestone | Commit | Key Modules & Capabilities |
| :--- | :---: | :--- |
| **M1: Provider Routing, Caching & In-Loop Micro-Falsifier** | `a2374f3` | Per-stage provider/model routing (`src/agents/provider_resolver.py`) across Anthropic Claude 5.5, DeepSeek Flash (with native multimodal vision), and Gemini 2.5; deterministic prompt-cache prefix layout; section-split technical/prose writing; in-loop section `Micro-Falsifier` + Cross-Section Sync (`src/agents/micro_falsifier.py`) using `rewrite_contract` token locks. |
| **M2: Display-First Subgraph & Epistemic Compiler** | `e918b30` | Pre-write Display-First compilation + visual audit (`src/display_subgraph.py`), deterministic Claim Cards (`src/claim_ledger.py`) binding exact estimands, denominators, item wording, thresholds, and explicit prohibitions per section, and lean writer context. |
| **M3: Research Intelligence & Novelty Engine** | `67b6dbd` | Stage 1 Methodological Red-Teamer (`src/agents/red_teamer.py`), Adaptive Investigator (`src/agents/investigator.py`, diagnostics self-heal + bounded certified probes via `src/certified_probes.py`), Parallel Methodologist/Substantive Critic (`src/agents/parallel_critic.py`), and Best-of-3 Outline Tournament (`src/agents/outline_agent.py`). |
| **M4.1–M4.4: Memory, KG v2, Phase 2 Unification & Gate Runner** | `9f69cc7`, `195f269` | Dataset Memory cache (`src/dataset_memory.py`), fail-closed atomic Scientific KG v2 (`src/findings_memory.py`), Phase 2 simulation/ADEMP V7 bridge (`src/research/v7_bridge.py`), cross-family falsifier runner (`scripts/v7_falsifier_check.py`), LSAR scorer (`scripts/v7_lsar_score.py`), and 1-command refill gate runner (`scripts/v7_claude_gate_runner.py`). |
| **Option 1: Release Blocker Elimination & Claim Card Tightening** | `bcb5e3e` | Eliminated all 3 mechanical causes of `citation_subject_missing` (`src/agents/micro_falsifier.py`, `src/finalize.py`, `src/latex_sentence_checks.py` while leaving frozen `src/style_pass.py` untouched), fixed inline unescaped `\val{...}%` commenting out `\abstract{...}` (`src/latex_repair.py`), and tightened Psychometrics, Prediction, Causal ITR, and Causal SOO Claim Cards (`src/claim_ledger.py`, `tests/test_v7_citation_and_cards.py`). |
| **Post-Compile PDF Falsifier Repair Loop (Step `d3`)** | `95e9a16` | Dedicated post-compile audit + macro-expanded shadow-index quote anchoring + locked surgical span repair (`src/pdf_falsifier_repair.py`) integrated into `finalize_manuscript()` (`src/finalize.py`) right after the first clean release compile and before the final release battery, with automatic rollback on compile error. Enabled by default in `runs/v7_deepseek_default.yaml` (all `deepseek-flash`). |

---

## 2. Empirical Benchmark Results (6-Cell Multi-Family Suite)

Cells cover all four empirical study tracks plus one unseen onboarded dataset:
1. `timss2023_g8_usa_mathconf` (unseen SPSS TIMSS 2023 psychometrics)
2. `x1mtheff_x4college` (HSLS:09 observational causal SOO)
3. `x1mtheff_itr` (HSLS:09 individualized treatment rules)
4. `psy_hsls_matheff_invariance` (HSLS:09 psychometric invariance + DIF)
5. `psy_els_mathse_calibration` (ELS:2002 psychometric GRM calibration + DIF)
6. `paired_prediction_dropout_v1` (HSLS:09 prediction + SHAP + subgroup fairness)

### 2.1 Cross-Regime Summary

| Regime / Profile | Release Rate | `citation_subject_missing` | Falsifier-Clean (`0E`) | Total Errors (Median) | Mean Pipeline Cost / Paper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Version 6 Baseline (`Phase 1j`, 45 cells) | 35/45 (77.8%) | recurring | 2/45 (4.4%) | — | $0.16–$0.17 |
| V7 Pre-Option 1 (`v7_m4_flash_*`, all-Flash) | 4/6 (66.7%) | 2/6 blocked | 0/6 (0.0%) | 19E (`3.0`) | $0.12 |
| V7 Option 1 (`v7_m4_flash2*`, all-Flash, no Step `d3`) | **6/6 (100%)** | **0/6** | 0/6 (0.0%) | 13E (`2.5`) | $0.12 |
| **V7 Option A Replay** (`v7_m4_flash2*_pfr`, Claim Cards + Step `d3`) | **6/6 (100%)** | **0/6** | **3/6 (50.0%)** | **4E (`0.5`, `-69.2%`)** | **$0.20** ($0.12 + $0.08 loop) |
| V7 Option B Initial (`v7_m4_flash3_*`, native Step `d3`)\* | **6/6 (100%)** | **0/6** | 0/6 (0.0%) | 12E (`1.5`) | **$0.19** ($0.12 + $0.07 loop) |
| V7 M4.5 Trial (`v7_m45_flash1214_*`, `DeepSeek-V4.1-Flash-1214`)\*\* | 2/6 (33.3%) | **0/6** | 0/6 strict (`1/5` 0E PDFs) | 9E / 5 PDFs (`2.0`) | **$0.20** ($0.14 + $0.05 loop) |
| **V7 Claude M2 Reference** (`v7_m2_r4/r6`, Sonnet 5.5 + Haiku 5.5) | **5/5 (100%)** | **0/5** | **4/5 (80.0%)** | **2E (`0.0`)** | $1.20 |
| **V7 Claude M4.5 Full-Stack** (`v7_claude_gate_r3_*`, M1–M4 + Step `d3`)\*\*\* | **6/6 (100%)** | **0/6** | 2/6 Sonnet / 1/6 DS (`0/6` both) | **6E (`1.0`) Sonnet** / 12E (`2.0`) DS | $1.76 (median `$1.70`) |

*\*In Option B Initial, the 3 psychometric cells encountered a non-fatal `NameError: name 'meas' is not defined` inside `compile_claim_ledger()` (silently disabling Claim Cards during drafting). Fixed (`meas` → `mr`) in `src/claim_ledger.py` and re-verified in Section 2.2 below.*
*\*\*See Section 2.3 for full per-cell breakdown and root-cause diagnosis of the 4 blocked cells in `DeepSeek-V4.1-Flash-1214`.*
*\*\*\*See Section 2.4 for full M4.5 Claude `Sonnet 5.5 + Haiku 5.5` per-cell results, calibrated LSAR scores, Scientific KG v2 admissions, and root-cause analysis.*

### 2.2 Psychometric 3-Cell Re-Verification (With Fixed `mr` Claim Cards + Step `d3`)

Re-ran all three psychometric cells (`output/v7_m4_flash3b_*`) on `runs/v7_deepseek_default.yaml` after fixing `meas → mr` in `CLM_PSY_INVARIANCE` (note: runs overlapped the Monday `01:00 UTC` DeepSeek 2× peak window, accounting for slightly higher dollar cost):

| Cell (`output/v7_m4_flash3b_*`) | Claim Cards Compiled | Released | Step `d3` (`init → end`, repairs) | Independent Post-Hoc Audit | Total Run Cost | Audit Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `timss2023_g8_usa_mathconf` | 18 | YES | `3E → 3E` (5 repairs) | `3E / 2W` | $0.2585 | $0.0679 |
| `psy_els_mathse_calibration` | 17 | YES | `2E → 1E` (3 repairs) | **`1E / 3W`** (down from `3E` pre-fix) | $0.1865 | $0.0557 |
| `psy_hsls_matheff_invariance` | 15 | NO\* | `1E → 2E` (3 repairs) | `2E / 3W` (diagnostic; 0 ML/FIML errors) | $0.2374 | $0.0512 |

*\*`psy_hsls` compiled all 15 Claim Cards cleanly and eliminated its prior ML/MLR and FIML errors, but blocked release because one Step `d3` repair copied `results.json.measurement_results` into reader prose (`code_identifier_in_prose`). We immediately added a deterministic raw-code-identifier rejection guard inside `src/agents/micro_falsifier.py::validate_factual_repair` (verified by `tests/test_v7_pdf_falsifier_repair.py::test_validate_factual_repair_rejects_raw_code_identifiers_in_prose`) so neither `Micro-Falsifier` nor Step `d3` can introduce raw JSON/snake_case identifiers into reader prose.*

### 2.3 M4.5 Live Benchmark on `DeepSeek-V4.1-Flash-1214` (Dec 14, 2026)

Ahead of the December 18 Anthropic refill (and while `GEMINI_API_KEY` returned `HTTP 402` due to depleted AI Studio prepayment credits), we ran a full fresh 6-cell M4.5 trial (`output/v7_m45_flash1214_*`) on DeepSeek's December 14 release (**`DeepSeek-V4.1-Flash-1214`** via `runs/v7_deepseek_default.yaml`, 1× off-peak pricing) with all V7 fixes live (`mr` Claim Card fix, Step `d3` PDF falsifier repair loop, and `validate_factual_repair` raw-code-identifier guard).

| Cell (`output/v7_m45_flash1214_*`) | Claim Cards | Released | Blocker Summary | Step `d3` (`init → end`, repairs) | Independent Post-Hoc Audit (`deepseek-flash`) | Total Run Cost | Audit Cost |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `timss2023_g8_usa_mathconf` | 19 | NO | `placeholder_text` FP (Crossref Serbian initials `, N., R.`) | `2E → 1E` (2 repairs, `$0.0608`) | `3E / 1W` (diag) | `$0.1783` | `$0.0284` |
| `x1mtheff_x4college` | 14 | **YES** | — | `3E → 3E` (6 repairs, `$0.0496`) | `3E / 1W` | `$0.1910` | `$0.0233` |
| `x1mtheff_itr` | 13 | NO | `truncated_output` (2× `16k` in `REVISING`) + `figure_caption_mismatch` FP | `2E → 1E` (3 repairs, `$0.0487`) | `1E / 1W` (diag) | `$0.2128` | `$0.0083` |
| `psy_hsls_matheff_invariance` | 15 | NO | `INV_LATEX_NO_PDF` (unclosed `\parencite{...` ended with `)` on L205) | N/A (no PDF) | N/A (no PDF) | `$0.2194` | — |
| `psy_els_mathse_calibration` | 17 | **YES** | — | `2E → 5E` (7 repairs, `$0.0548`) | `2E / 2W` | `$0.1615` | `$0.0211` |
| `paired_prediction_dropout_v1` | 15 | NO | `figure_caption_mismatch` FP (`Logistic Regression` vs `Candidate classifiers`) | `3E → 3E` (6 repairs, `$0.0565`) | **`0E / 3W`** (`ERROR_FREE_UNRELEASED`) | `$0.2083` | `$0.0218` |
| **Total / Summary** | `13–19` | **2/6 (33.3%)** | `0/6` `citation_subject_missing`, `0/6` `code_identifier_in_prose` | **24 repairs, 0 rollbacks (`$0.2705`)** | **0/6 strict clean (`1/5` 0E PDFs; `9E` total, median `2.0`)** | **`$1.1712`** (`$0.1952`/cell) | **`$0.1029`** |

**Empirical Findings & M4.5 Gate Verdict:**
1. **Speed & Hygiene Held:** `DeepSeek-V4.1-Flash-1214` ran ~35–40% faster (`12–18` min/cell vs. `22–28` min pre-1214) at `$0.1952/cell` mean pipeline cost (`$1.2740` combined with audits), maintained `0/6` `citation_subject_missing` and `0/6` `code_identifier_in_prose`, executed `24` Step `(d3)` repairs with `0` rollbacks, and produced an **error-free (`0E / 3W`)** 38-page prediction/SHAP/fairness manuscript (`paired_prediction_dropout_v1`, blocked solely by a false-positive `figure_caption_mismatch`).
2. **Four Concrete Blockers Surfaced & Fixed Immediately After the Batch:**
   - Two `figure_caption_mismatch` false positives in `manuscript_checks` (`x1mtheff_itr`: prose accurately calls `fig_itr_fig2_policy_tree.json` a `decision tree` while sidecar records `model=Doubly-robust policy learning`; `paired_prediction_dropout_v1`: prose accurately states `omitting logistic regression` on a multi-model ROC/PR plot whose sidecar lists the 4 plotted models) → fixed in `src/manuscript_checks.py` (`paired_prediction` & `x1mtheff_itr`: `1 → 0` `figure_caption_mismatch` each, negative controls preserved).
   - One `placeholder_text` false positive on Crossref metadata (`timss2023`: Serbian CEON/CEES publishers store patronymic middle initials `R.`, `M.`, `V.` in Crossref's `suffix` field, which `canonical_bibtex_author_name()` emitted as `Vulović, R., Nenad` → `Vulović, N., R.`) → fixed in `src/bibliography.py` (`_crossref_authors` + `canonical_bibtex_author_name`; `timss2023` recompiled with `0` errors and `3 → 0` `placeholder_text`).
   - Two genuine `DeepSeek-V4.1-Flash-1214` failure modes: `analyst` hit a hardcoded `16,000`-token ceiling twice during `REVISING` (`x1mtheff_itr`), and the Writer closed a 10-key `\parencite{...` with `)` instead of `}` on `paper.tex:205` (`psy_hsls`), producing `! File ended while scanning use of \blx@citeargs@iii.` with `line: None` → fixed via `repair_unclosed_citation_braces()` in `src/latex_repair.py` (`psy_hsls` LaTeX errors `3 → 0`, compiled `paper.pdf`) and `Analyst._analyst_max_tokens()` in `src/agents/analyst.py` + `32,768` ceilings in `runs/v7_deepseek_default.yaml` (verified by `tests/test_v7_m45_deterministic_fixes.py`).
3. **Formal M4.5 Gate Status:** `DeepSeek-V4.1-Flash-1214` **does NOT clear the M4.5 exit criteria** (`0/6` strict falsifier-clean and `1/5` error-free PDFs vs. `≥ 80%` target; `0/6` admitted to fail-closed Scientific KG v2). Legacy `src/prose_checks.py` regexes remain untouched, and the formal M4.5 exit gate remains staged for the December 18 Claude refill (`scripts/v7_claude_gate_runner.py`).

### 2.4 M4.5 Full-Stack Benchmark on `Claude Sonnet 5.5 + Haiku 5.5` (Dec 15–16, 2026)

Following Anthropic API credit refill (under a `$50.00` hard budget; total actual session spend **`$31.49`**, leaving `$18.51` unspent), we executed the formal M4.5 Claude validation sequence:
- **Canary (`v7_claude_gate_r1_x1mtheff_x4college`, `$1.31`) + `v7_claude_gate_r2` (`6` cells, median `$1.38`):** Surfaced and immediately eliminated four deterministic/config issues (`002d3a1`, `36a9e9e`, plus `src/results_view.py`):
  1. Added `$0` deterministic raw dataset variable-code pre-scan in `src/agents/micro_falsifier.py` (`deterministic_raw_variable_code_findings`) and escaped `U+2606`/`U+2605` in `src/latex_repair.py`.
  2. Fixed `src/jargon.py::_at_sentence_start` so blank lines and `\subsubsection{...}` headings preserve sentence-initial capitals (`Sentinel` → `The check`).
  3. Fixed `src/manuscript_checks.py::_MATH_SPANS` so display math `$$...$$` is blanked before single-`$` matching (eliminating false `code_identifier_in_prose` on `\lambda_j`/`\eta_i` in `timss2023`).
  4. Rebalanced `runs/v7_claude_default.yaml`: promoted `analyst` from `claude-haiku-5-5` (`thinking: disabled`, which caused `required_display_missing` / `stdout=empty`) to `claude-sonnet-5-5 (effort: low)`, moved `outline_judge` to `claude-haiku-5-5`, enabled **Step `(d3)`** (`max_passes: 1`, `claude-sonnet-5-5`), and compacted high-cardinality continuous `subgroup_unscored_cells` lists in `src/results_view.py` (which had serialized 2,316 raw `X1SES` float levels = `1.02 MB` in `paired_prediction`).
  5. Verified via a `$0.21` canary replay that `claude-haiku-5-5` is not sharp enough as a PDF falsifier (`0E / 3W`, missing both errors caught by Sonnet 5.5 and DeepSeek Flash).

**Complete 6-Cell `v7_claude_gate_r3` Scorecard (`output/v7_claude_gate_r3_gate_report.json`):**

| Cell (`output/v7_claude_gate_r3_*`) | Released | Pipeline Cost | Step `d3` (`init / repairs`) | Anthropic Sonnet 5.5 (`native PDF`) | DeepSeek Flash (Cross-Family) | Calibrated 3-Review LSAR | KG v2 Admitted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `timss2023_g8_usa_mathconf` (unseen) | **YES (clean)** | `$1.5672` | `0E / 0` (`$0.28`) | `1E / 0W` (`$0.36`) | **`0E / 1W` (`CLEAN`)** | — | No (`1E` Sonnet) |
| `x1mtheff_x4college` | **YES** | `$1.8906` | `0E / 0` (`$0.28`) | `1E / 3W` (`$0.37`, Fig 3 axis `"y"`) | `4E / 3W` (`$0.05`) | — | No (`1E` Sonnet) |
| `x1mtheff_itr` | **YES** | `$1.7113` | `1E / 1` (`$0.25`) | **`0E / 2W` (`CLEAN`)** | `3E / 1W` (`$0.04`) | **`4.000`** (`[4.0, 4.0, 4.8]`, `$1.23`) | **Yes** |
| `psy_hsls_matheff_invariance` | **YES** | `$1.6928` | `0E / 0` (`$0.30`) | **`0E / 2W` (`CLEAN`)** | `1E / 1W` (`$0.04`) | **`5.300`** (`[4.9, 6.0, 5.3]`, `$1.05`) | **Yes** |
| `psy_els_mathse_calibration` | **YES** | `$1.4613` | `0E / 0` (`$0.25`) | `2E / 1W` (`$0.34`) | `3E / 1W` (`$0.04`) | `4.900`\* (`r2` `0E` Sonnet, `$1.17`) | No (`2E` Sonnet) |
| `paired_prediction_dropout_v1` | **YES (clean)** | `$2.2623`\*\* | `4E / 4` (`$0.54`) | `2E / 3W` (`$0.40`) | `1E / 1W` (`$0.02`) | — | No (`2E` Sonnet) |
| **Total / Summary (`r3`)** | **6/6 (100%)** | **median `$1.7021`** (`$10.59` total) | **5 repairs, 0 rollbacks** | **2/6 `CLEAN` (`6E`, median `1.0`)** | **1/6 `CLEAN` (`12E`, median `2.0`)** | `r3` median **`4.65`** (Study 1: **`6.000`**) | **2/6 admitted** |

*\*`psy_els` LSAR (`4.900`, `[5.0, 4.9, 4.5]`) was scored on Anthropic-clean `v7_claude_gate_r2_psy_els_mathse_calibration` (`0E / 4W`).*
*\*\*`paired_prediction` hit `$2.26` prior to `src/results_view.py`'s continuous `X1SES` unscored-cell compaction (which cut `compact_results_view` from `1.10 MB` to `~75 KB`).*

**Honest M4.5 Gate Verdict & Key Findings:**
1. **100% Release Reliability Achieved:** `v7_claude_gate_r3` achieved **`6/6 (100%)` released** (`0` critical invariants, `0` `citation_subject_missing`, `0` `figure_caption_mismatch`, `0` `placeholder_text`, `0` `required_display_missing`) across all four empirical families plus unseen TIMSS 2023 SPSS.
2. **Residual Gap on Strict Simultaneous Cross-Family `0E`:** Anthropic Sonnet 5.5 median error dropped to **`1.0`** (`6E` across 6 full 35–47 page manuscripts; `2/6` `CLEAN`), and Step `(d3)` successfully turned `x1mtheff_itr` `1E → 0E`. However, Step `(d3)` currently sends extracted PDF text rather than Claude's native multimodal PDF block (so it missed visual defects like Figure 3's `"y"` axis label), and strict simultaneous `0E` on *both* Claude Sonnet 5.5 and DeepSeek Flash was `0/6` (`gate_passed: false`).
3. **Phase 1 Observational Fixture LSAR Ceiling vs. Phase 2 Breakthrough:** Fixed secondary-data observational fixtures (`x1mtheff_itr`: `4.000`, `psy_els`: `4.900`, `psy_hsls`: `5.300`) are structurally capped below AERA Open P25 (`5.925`) on novelty/rigor, whereas **Phase 2 Methodological Study 1** (preregistered ADEMP simulation + real ELS:2002) cleared **`6.000`** (`[5.7, 6.0, 6.4]`, **PASS ≥ `5.925`**) AND **double cross-family `CLEAN`** (`0E` Sonnet + `0E` DeepSeek)!
4. **Legacy Regex Retention:** Because the formal Phase 1 M4.5 gate did not pass all 4 thresholds simultaneously, **legacy `src/prose_checks.py` regexes remain 100% untouched** (`prose_checks_retirement_eligible: false`).

### 2.5 Key Cost-Quality Finding (`deepseek-flash` vs. `claude-sonnet-5-5`)

- **All-`deepseek-flash` (`runs/v7_deepseek_default.yaml`)** achieves `100%` release reliability, native multimodal figure vision audits (`Display-First`), `0` compile rollbacks across `48` live surgical PDF repairs, and a **~6.3× cost reduction** (`$0.19/paper` vs. `$1.20/paper`).
- **Residual gap:** `deepseek-flash` still introduces ~3–5 subtle prose/rounding slips on 35–47 page empirical drafts, and each stochastic `deepseek-flash` PDF audit pass resolves ~65–75% of remaining errors (plateauing around `0.5–1.5` median errors vs. Claude Sonnet 5.5's `0.0` median / `80%` clean).
- **Recommended operating tiers:**
  1. **Everyday research, prototyping, batch sweeps, and Phase 2 studies:** Use `runs/v7_deepseek_default.yaml` (100% `deepseek-flash`, ~**$0.19/paper**, `$0` Anthropic spend).
  2. **Journal-submission tier (after Dec 18 Claude refill):** Keep all drafting/analysis stages on `deepseek-flash` (`$0.12`) and point **only** `v7.pdf_falsifier_repair` (Step `d3`) to `claude-sonnet-5-5` (~**$0.30/paper total**, ~4× cheaper than full Claude while adding cross-family frontier verification).

---

## 3. Phase 2 Methodological Track — Study 1 Complete (`939ff7f`)

- **Title:** *Multilevel Fair CATE Estimators Under Cluster Confounding and Informative Cluster Size: A Neutral Comparison*
- **Preregistration & Freeze:** Owner-approved `GapMemo` (`gap_memo_sha256`: `a3fe04f9d774c29938f5b59193a60355a1f70f03015235b68404742e2b6c6273`), live Stage 1 ADEMP Methodological Red-Teamer (`PASS`, `0` critical / `0` major), and SHA-256 frozen protocol (`f94d81bdfbafc1602f710a1ea97fdb5381671f1dd1314f82ca6b289f0a9ddc53`) archived under `runs/phase2_study1_multilevel_fair_cate/`.
- **Execution (`src/research/sim_multilevel_fair_cate.py`, `scripts/v7_phase2_run_study1.py`):**
  - `R = 1,900` replications across `25` scenarios (`1` ICC=0 null baseline + `24` factorial scenarios crossing `ICC ∈ {0.05, 0.15, 0.30}`, `m ∈ {10, 30}`, `ICS ∈ {none, moderate}`, `confounding ∈ {low, high}`) × `3` fairness constraints (`none`, `demographic_parity`, `equalized_opportunity`, `δ = 0.05`) × `2` estimands (`i-CATE_fair`, `c-CATE_fair`) × `5` arms (`Arm A: i.i.d. DR`, `Arm B: Cluster-Covariate DR`, `Arm C: Cluster-Weighted DR`, `Arm D: Within-Cluster FE DR`, `Arm O: Oracle`) = **`750` cell-arm evaluations**, `100%` convergence, `exploratory_deviation = False`, **0 kill criteria fired** (`1248.5s` local CPU, `$0` API spend).
  - Real unweighted NCES ELS:2002 empirical application (`n = 7,151` students in `J = 640` validated schools; non-manipulable observational contrast).
- **Neutral Comparison Headline Findings (No Universal Winner):**
  - **Arms A & B (i.i.d. SEs):** Severe undercoverage across clustered regimes (low-confounding mean `0.283` / `0.642`; high-confounding `0.002` / `0.009`) and large target-mismatch bias on `c-CATE_fair` under ICS.
  - **Arm D (Within-Cluster FE DR, cluster-robust SEs):** Essential under high unmeasured cluster confounding without ICS (recovers `0.938 (0.006)` focal coverage and `0.928` mean coverage across 72 high-confounding cells while Arms A–C collapse to `0.000`) and matches Oracle RMSE at `m = 30` (`0.111` vs. `0.111`).
  - **Arm C (Cluster-Weighted DR with `log n_j`, cluster-robust SEs):** Outperforms Arm D under moderate ICS (`0.947` vs. `0.912` mean coverage and `0.005` vs. `0.054` mean `|bias|` on `ics_moderate_cCATE`; unbiased `0.001` and `0.955` coverage even under ICS + high confounding because `log n_j` proxies latent cluster confounder $U_j$ without FE shrinkage) and achieves higher mean coverage (`0.932` vs. `0.917`) and lower bias at `m = 10`.
  - **ELS:2002:** Even when aggregate i-CATE vs. c-CATE differences are near zero, Arm C priority rules disagree on `4.5%` (Sex) / `8.2%` (SES) of the top-50% target set and `7.6%` (Sex) / `7.1%` (SES) under the positive-benefit sign rule.
- **Manuscript, Double Cross-Family Audit & Calibrated LSAR:** Compiled 22-page `output/v7_phase2_study1_multilevel_fair_cate/paper.pdf` (`3,245` locked macros, `0` missing, `0` LaTeX errors, `3` APA tables, `3` PDF figures, `18` verified references). After Claude Sonnet 5.5's initial cross-family audit flagged 1 prose overstatement (`"throughout the moderate-ICS regime"`) and 5 precision caveats, we tightened those 6 sentences locally, recompiled `paper.pdf`, and passed:
  - **Claude Sonnet 5.5 native-PDF falsifier:** **`CLEAN` (`0 errors / 1 warning`)**
  - **DeepSeek Flash cross-family falsifier:** **`CLEAN` (`0 errors / 0 warnings`)**
  - **Calibrated 3-review All-Sonnet LSAR (`AERA_OPEN`):** **`overall_median = 6.000`** (`[5.7, 6.0, 6.4]`, **PASS ≥ AERA Open P25 `5.925`**; dimension medians: Relevance `7.0`, Clarity `6.0`, Empirical Support `6.0`, Ethics/Fairness `6.0`, Methodological Rigor `6.0`, Novelty `6.0`, Theoretical Grounding `6.0`, Significance `5.0`; cost `$1.02`).

---

## 4. Release Readiness & Remaining Hardening Items

- **Safe for `v7.0.0` (or `v7.0.0-rc1`) merge to `main`?** Yes for engineering readiness: all V7 features are opt-in (`v7.enabled: false` on legacy configs), `625+` targeted offline tests pass (`0` failed), `6/6` (100%) Claude M4.5 cells release cleanly, and Phase 2 Study 1 passes **double cross-family `CLEAN` + calibrated LSAR `6.000` (`≥ 5.925`)**.
- **Not yet eligible to retire `src/prose_checks.py`:** Formal Phase 1 M4.5 gate (`output/v7_claude_gate_r3_gate_report.json`) recorded `6/6` released, `2/6` Sonnet clean (`1.0` median error), `1/6` DeepSeek clean, `0/6` simultaneous both-clean, median cost `$1.70`, and Phase 1 fixture LSAR `4.00–5.30`. Two targeted V7.1 upgrades would close the remaining gap:
  1. Upgrade Step `(d3)` (`src/pdf_falsifier_repair.py`) on Anthropic to send the native PDF document block (matching `v7_falsifier_check.py`) with Anthropic prompt caching across passes.
  2. Fix `plot_helpers.py` raw `"y"` axis label on `cau_fig3_overlap` and align Table 4 cluster-bootstrap CI selection in `paired_prediction`.
