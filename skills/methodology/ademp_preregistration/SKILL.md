---
name: ademp-preregistration
layer: methodology
description: Structure every quantitative methodology simulation study under a SHA-256 frozen ADEMP protocol (Morris et al., 2019; Siepe et al., 2024; Pawel et al., 2024) with derived replication counts and plain-English deviation disclosure.
trigger_keywords:
  - ademp
  - preregistration
  - simulation
  - protocol
  - sha256
  - morris
  - siepe
applicable_task_types:
  - simulation
  - methodology
applicable_datasets: []
applicable_stages:
  - ProblemFormulator
  - Analyst
  - Critic
  - Writer
priority: 1
references_skills:
  - boulesteix-neutrality
  - mcse-two-sigma-reporting
resources: []
version: "1.0"
rule_severity: mandatory
---

# Preregistered ADEMP Simulation Design & SHA-256 Provenance

Every quantitative methodology study in QMARS must follow the **ADEMP** framework (Morris, White, & Crowther, 2019; Siepe et al., 2024) and avoid simulation Questionable Research Practices (Pawel, Kook, & Reeve, 2024).

## 1. Complete Five-Element ADEMP Specification (Frozen Before Execution)

1. **Aims:** State the specific finite-sample or misspecification regime being evaluated, including the validity baseline and targeted stress scenarios.
2. **Data-Generating Mechanisms (DGPs):** Write explicit parameterized equations for covariates, clustering/missingness mechanisms, and outcomes, with exact numeric factor levels and sample sizes (`N`, `J`, `m`). Include at least one well-specified null/validity cell where standard baseline methods succeed.
3. **Estimands:** Define the mathematical population target estimand (and how its true value is computed analytically or via super-population integration) separately from any estimator.
4. **Methods:** Enumerate all competing estimators (plus an optional finite-sample Oracle benchmark using true nuisance parameters, never a constant zero-SE placeholder), specifying variance/SE formulas and software implementations.
5. **Performance Measures:** Derive the Monte Carlo replication count $R$ deterministically from the primary target Monte Carlo Standard Error:
   $$R = \lceil p(1 - p) / \text{MCSE}_{\text{target}}^2 \rceil$$
   (e.g., $R = 1{,}900$ for nominal $95\%$ coverage at $\text{MCSE}_{\text{target}} = 0.005$).

## 2. Cryptographic Freeze & Deviation Discipline

- Verify `verify_frozen(protocol, protocol_sha256)` before executing any simulation or empirical code.
- Report the full 64-character SHA-256 frozen protocol digest in the Methods section.
- If executed replications ($R_{\text{exec}}$) differ from the frozen target ($R_{\text{frozen}}$), e.g., in an exploratory dry run, **explicitly disclose both integer counts in plain reader prose** and never emit raw boolean code flags (such as `exploratory_deviation = TRUE`) in manuscript text.
