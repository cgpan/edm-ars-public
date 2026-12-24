# QMARS — Quantitative Methods Automated Research System

> **Naming note (`QMARS` replaces `EDM-ARS` / `EDMARS`):** **QMARS** is the direct successor to—and replacement for—**EDM-ARS** (*Educational Data Mining Automated Research System*). The system began in educational data mining and has grown into a general-purpose quantitative research tool spanning psychology, statistics, education, epidemiology, and sociology. The repository path (`edm-ars-public`), legacy `python -m src.main` CLI, and `EDM_ARS_*` environment variables still work as before, while `qmars` (`python -m qmars`) is now the primary package and command-line interface.

QMARS (`v12.0.0`) is an automated multi-agent system for designing, executing, and verifying quantitative research studies. Instead of asking a language model to invent results in free text, QMARS searches live academic literature, pauses for human approval on the study design, runs real Python and CRAN R code in an isolated environment, and compiles a LaTeX manuscript where every reported number is bound to a generated `\val{}` macro from the underlying statistical output.

---

## What QMARS Covers

QMARS supports three research tracks across **20 journal profiles**:

| Track | Typical Use Cases | Core Statistical Engines |
|---|---|---|
| **Methodology** (`--track methodology`, default) | Monte Carlo estimator benchmarks, variance/coverage stress tests, asymptotic proofs, applied illustrations | Crossed factorial simulations (`R >= 1,900`), `SymPy` proof checks, batch CRAN R (`lme4`, `clubSandwich`, `survey`, `lavaan`, `mice`, `metafor`) |
| **Meta-Analysis** (`--track meta_analysis`) | PRISMA 2020 / APA MARS research syntheses, multilevel correlated effects, MASEM, network meta-analysis | 3-level CHE + `clubSandwich` CR2 RVE (`metafor`), two-stage MASEM (`lavaan`), frequentist NMA (`netmeta`), 4-method publication-bias checks (`weightr`, PET-PEESE) |
| **Empirical** (`python -m qmars empirical`) | Observational causal inference (AIPW, PSM, IPW, DiD, RD, IV), prediction & fairness audits, ITRs, psychometrics | Fixed host causal/ML engines (`scikit-learn`, `xgboost`, `dowhy`, `statsmodels`) and R psychometrics (`lavaan`, `mirt`, `psych`, `difR`, `CDM`) |

---

## Installation

Python **3.11+** and a working **LaTeX** distribution (`pdflatex` and `bibtex`/`biber` on `PATH`) are required.

```bash
git clone https://github.com/cgpan/edm-ars-public.git
cd edm-ars-public
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

**R (4.4+)** is needed for psychometric models, CRAN simulation batches, and meta-analysis engines:

```r
install.packages(c(
  "lavaan", "mirt", "psych", "semTools", "difR", "CDM",
  "lme4", "clubSandwich", "survey", "mice",
  "metafor", "metadat", "netmeta", "weightr"
))
```

**Docker** is optional. When `sandbox.enabled: true` in `config.yaml`, generated scripts run inside a network-disabled container (`docker build -t edm-ars-sandbox:latest .`); otherwise execution falls back to a local subprocess.

---

## Model Backends & API Keys

Configure credentials in environment variables or a local `.env` file (copied from `.env.example`):

- **Paid API mode (`CLAUDE_BACKEND=api` or DeepSeek/OpenAI):** set `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, or `OPENAI_API_KEY` (plus optional `SEMANTIC_SCHOLAR_API_KEY` for higher literature rate limits).
- **Local Claude subscription CLI mode (`CLAUDE_BACKEND=cli`, `$0` API spend):** if you have an active Claude subscription and [Claude Code CLI](https://claude.com/claude-code) installed (`claude auth login`), QMARS can run locally via `claude -p` without paid API billing. Child processes automatically strip conflicting API env vars and never silently fall back to paid API calls. See [`docs/CLAUDE_CLI_BACKEND.md`](docs/CLAUDE_CLI_BACKEND.md) for setup details.

```bash
.venv/bin/python scripts/claude_cli_smoke_test.py --preflight-only
```

---

## Quickstart

### 1. Methodological Study (Simulation + Real-Data Illustration)

By default, QMARS pauses after gap discovery so you can inspect and approve the study design before running simulations (`--hands-off` skips the prompt).

```bash
# Step 1: Discover open methodological gaps
CLAUDE_BACKEND=cli python -m qmars discover \
  --prompt "Compare multilevel CHE-RVE, 3PSM, and PET-PEESE under dependent outcomes" \
  --venue RESEARCH_SYNTHESIS_METHODS \
  --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml \
  --work-dir output/my_methods_study

# Step 2: Confirm a candidate design
python -m qmars confirm --work-dir output/my_methods_study --select 1 --note "Approved"

# Step 3: Freeze protocol, run Monte Carlo benchmark + empirical illustration, and compile PDF
CLAUDE_BACKEND=cli python -m qmars run \
  --work-dir output/my_methods_study \
  --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml \
  --certify-sonnet
```

### 2. Meta-Analysis & Research Synthesis

You can synthesize curated `CRAN::metadat` benchmarks, onboard your own CSV/Excel effect-size table (`qmars onboard --meta-table <file>`), or extract effect sizes from a folder of primary-study PDFs (`qmars extract-effects` followed by `qmars confirm-coding`).

```bash
CLAUDE_BACKEND=cli python -m qmars discover \
  --track meta_analysis \
  --dataset meta_assink2016 \
  --venue PSYCHOLOGICAL_BULLETIN \
  --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml \
  --work-dir output/my_meta_study

python -m qmars confirm --work-dir output/my_meta_study --select 1 --note "Approved"
CLAUDE_BACKEND=cli python -m qmars run \
  --work-dir output/my_meta_study \
  --profile runs/v12_qmars_claude_cli_sonnet_haiku.yaml
```

### 3. Empirical Secondary-Data Study & Dataset Onboarding

No raw microdata ships with this repository; place public-use files (such as NCES HSLS:09 or ELS:2002) under `data/raw/`, or onboard a new SPSS/CSV dataset with its documentation:

```bash
# Onboard an unseen SPSS or CSV dataset
python -m qmars onboard \
  --files data/raw/timss2023/bsgusam8.sav \
  --docs data/raw/timss2023/TIMSS_2023_User_Guide.pdf \
  --name gen_timss2023_math \
  --question "Evaluate gender measurement invariance of eighth-grade mathematics confidence" \
  --out output/my_onboarded_stage --live

# Run an empirical study (legacy `python -m src.main` remains compatible)
python -m qmars empirical \
  --research-spec output/my_onboarded_stage/research_spec.json \
  --output-dir output/my_empirical_paper
```

---

## Verification & External QMAR Gatekeeper

Every run saves a reproducible bundle (`paper.tex`, `paper.pdf`, `numbers.tex`, `references.bib`, `results.json`, `provenance_manifest.json`, and `replication_package/`). You can audit a compiled candidate offline:

```bash
CAND_DIR=output/my_methods_study/candidates/candidate_01_*
python -m qmars verify-theory --run-dir $CAND_DIR        # SymPy proof verification
python -m qmars compare-venues --run-dir $CAND_DIR --strict
python -m qmars verify-pipeline --run-dir $CAND_DIR      # SHA-256 & \val{} macro lineage check
```

For independent external peer-review gating, QMARS connects via a black-box subprocess to **[QMAR `v2.0.0`](https://github.com/cgpan/LSAR-public)** (*Quantitative Methods Auto-Reviewer*, which replaces the earlier `LSAR` reviewer):

```bash
export QMAR_HOME=/path/to/LSAR-public   # falls back to QMARS_REVIEWER_HOME / LSAR_HOME
python -m qmars qmar-gate --run-dir $CAND_DIR --venue RESEARCH_SYNTHESIS_METHODS --track methodology
```

---

## Repository Layout & Release History

- `qmars/` & `src/` — unified CLI, DAG kernel, statistical engines, display builders, and deterministic release checks.
- `r_helpers/` — CRAN R wrappers for meta-analysis, psychometrics, and multilevel/survey batch estimation.
- `data_registry/` — dataset contracts, 20 venue profiles, and canonical methodology citations.
- `skills/` & `agent_prompts/` — stage prompts and modular `SKILL.md` domain rules.
- **Architecture & benchmark reports:** [`V12_REPORT.md`](V12_REPORT.md) (meta-analysis & QMAR v2 audit), [`V11_REPORT.md`](V11_REPORT.md), [`V10_REPORT.md`](V10_REPORT.md), [`V9_REPORT.md`](V9_REPORT.md), [`V8_REPORT.md`](V8_REPORT.md) (`EDM-ARS -> QMARS` transition), and [`V7_REPORT.md`](V7_REPORT.md).

### Known Limitations

- **Treat outputs as unreviewed drafts.** Typed `\val{}` macros and code-built tables prevent fabricated numbers in displays, but smaller writer models can still misstate cross-table comparisons or substantive nuance in prose. Always check claims against `results.json` and `replication_package/`.
- **Public-use survey constraints.** Where public-use files suppress primary sampling units or school IDs, analyses report unweighted or pseudo-cluster estimates and note that limitation explicitly.

---

## Tests

```bash
pytest tests/ -q -m "not slow" -k "not integration"
python scripts/audit_public_paths.py
ruff check qmars/ src/ tests/
```

---

## Citation & License

If you build on QMARS or the original EDM-ARS architecture, please cite:

```bibtex
@techreport{pan2026edmars,
  title={{EDM-ARS}: A Domain-Specific Multi-Agent System for Automated Educational Data Mining Research},
  author={Pan, Chenguang and Zhang, Zhou and Xiao, Weixuan and Yao, Chengyuan}, % audit-allow-path
  institution={arXiv},
  number={arXiv:2603.18273},
  type={Technical Report},
  year={2026},
  url={https://arxiv.org/abs/2603.18273}
}
```

MIT License — see [`LICENSE`](LICENSE). Keep the automated-generation disclosure when adapting generated manuscripts for publication.
